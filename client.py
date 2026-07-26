import sys
# Python 3 verification
if sys.version_info < (3, 0):
    print('Please use Python 3.')
    sys.exit()

import argparse
from datetime import datetime
import json
import networkx as nx
import os
from requests.packages.urllib3.util import Retry
from requests.adapters import HTTPAdapter
from requests import Session
import time

LOCAL_URL = 'http://127.0.0.1:5000/api/'

### Implements a stateful client that interacts with the server.
class Client:
    def __init__(self, graph_name=None, instance_name=None):
        self.graph_name = graph_name
        self.instance_name = instance_name
        self.base_url = LOCAL_URL

        self.session = Session()
        self.session.mount('http://', HTTPAdapter(max_retries=Retry(total=30,
            status_forcelist=[429, 500, 503], backoff_factor=1,
            allowed_methods=frozenset(['GET', 'POST']))))

        self.last_request = time.perf_counter()

        log_filename = datetime.now().strftime('logs/log_%y%m%d_%H%M.txt')
        if not os.path.exists('logs'):
            os.makedirs('logs')
        self.log = open(log_filename, 'a+')

        
        self.__print__('Client initialized! ')

    ### Starts a rescue; a session between client and server. To be terminated
    ### with an end() call.
    ### Returns False if an error occurred, True otherwise.
    # Locally stores graph : a weighted graph representing the city
    #                        (format found below),
    #                home  : the home vertex,
    #                k     : the number of students,
    #                l     : the number of bots in the city,
    #                s     : the time it takes a student to scout a vertex,
    # In addition, some data about the graph is stored for your convenience.
    #                n     : the number of vertices of the graph,
    #                m     : the number of edges of the graph.
    # Lastly, some bookkeeping is done, also for your convenience.
    #                time          : the elapsed time since the beginning.
    #                                This is initialized to 0.
    #                cant_scout    : a list of sets, each set representing the
    #                                vertices that student i may not scout.
    #                bot_count     : a list storing the number of bots at vertex
    #                                i.
    #                bot_locations : a list of vertex indices, one for each
    #                                known bot. Generated from bot_count.
    # Please note any unexpected changes you make to these variables may affect
    # the correctness of this skeleton.
    # 
    # We have provided you graph files in the form of *.edgelist. You're welcome
    # to modify these as you wish, but do note that ultimately you will be
    # tested on the exact graphs provided.
    # Graphs are stored in the following format (networkx weighted edgelist).
    # This is K_{3, 3} with random edge weights:
    # 1 4 10
    # 1 5 30
    # 1 6 40
    # 2 4 50
    # 2 5 20
    # 2 6 25
    # 3 4 15
    # 3 5 18
    # 3 6 40
    def start(self):
         request_data = {}

         if self.graph_name:
            request_data['graph'] = self.graph_name

         if self.instance_name:
            request_data['instance'] = self.instance_name

         status_code, response = self.__request__('start', request_data)
         if status_code in [400, 401, 403]:
            self.__print__('/start API ' + str(status_code) + ' Error: '
                + response['error'] )
            return False
         elif status_code != 200:
            self.__print__('/start API ' + str(status_code) + ' Error.')
            return False

        
         if self.graph_name:
            graph_name = 'test_graphs/' + self.graph_name.replace('.json', '') + '.json'
         else:
            graph_name = 'test_graphs/' + response['city'] + '.json'

         self.G = self.graph = self.city = self.__read_graph__(graph_name)
         self.h = self.home = response['home']
         self.k = self.students = response['k']
         self.l = self.bots = response['l']
         self.s = self.scout_time = response['s']

         self.n = self.v = len(self.graph)
         self.m = self.e = self.graph.size()

         self.time = 0
         self.cant_scout = [set() for _ in range(self.k + 1)]
         self.bot_count = [0] * (self.n + 1)

         self.__print__('/start API Call succeeded (home = ' + str(self.home)
            + ', students = ' + str(self.students) + ', bots = '
            + str(self.bots) + ', scout_time = ' + str(self.scout_time) + ')!')
        
         print(">>> RUNNING INSTANCE: "+ str(response.get('instanceName')) + " | CITY: " + str(response.get('city')))
    
         return True

    ### Scouts a vertex with a set of students. Updates the time elapsed.
    ### Returns the students' reports (dictionary of student ids to booleans
    ### of whether they saw bots).
    ### Note that the report may be incorrect (students are unreliable).
    ### On error, returns None.
    def scout(self, vertex, students):
        if not isinstance(vertex, int):
            self.__print__('/scout API Error: vertex is not an integer. '
                + 'Skipping call.')
            return            
        if not isinstance(students, list) or len(students) == 0:
            self.__print__('/scout API Error: students is not a list or is an '
                + 'empty list. Skipping call.')
            return
        if vertex <= 0 or vertex > self.n:
            self.__print__('/scout API Error: vertex ' + str(vertex)
                + ' out of bounds [1, ' + str(self.n) + ']. Skipping call.')
            return
        if vertex == self.home:
            self.__print__('/scout API Error: vertex cannot be home. '
                + 'Skipping call.')
            return
        for student in students:
            if student <= 0 or student > self.k:
                self.__print__('/scout API Error: student ' + str(student)
                    + ' out of bounds [1, ' + str(self.k) + ']. Skipping call.')
                return
            if vertex in self.cant_scout[student]:
                self.__print__('/scout API Error: student ' + str(student)
                    + ' may not scout vertex ' + str(vertex) + '. Skipping call.')
                return

        status_code, response = self.__request__('scout',
            {'vertex': vertex, 'students': students})
        if status_code in [400, 401, 403]:
            self.__print__('/scout API ' + str(status_code) + ' Error: '
                + response['error'])
            return
        elif status_code != 200:
            self.__print__('/scout API ' + str(status_code) + ' Error.')
            return

        response['reports'] = {int(student): found for student, found in \
            response['reports'].items()}

        self.time = response['time']

        self.__print__('/scout API Call succeeded (v = ' + str(vertex)
            + ', s = ' + str(students) + ')! '
            + 'Bots found by students ' + ', '.join([str(student) \
                for student, found in response['reports'].items() if found]))
        return response['reports']

    ### Remotes all bots along edge frum->to. In other words, all bots (if any)
    ### on `frum` are moved to `to`.
    ### Returns the number of bots remoted.
    ### On error, returns None.
    def remote(self, frum, to):
        if not isinstance(frum, int):
            self.__print__('/remote API Error: frum is not an integer. '
                + 'Skipping call.')
            return
        if not isinstance(to, int):
            self.__print__('/remote API Error: to is not an integer. '
                + 'Skipping call.')
            return 
        if frum <= 0 or frum > self.n:
            self.__print__('/remote API Error: vertex \'from\' ' + str(frum)
                + ' out of bounds [1, ' + str(self.n) + ']. Skipping call.')
            return
        if to <= 0 or to > self.n:
            self.__print__('/remote API Error: vertex \'to\' ' + str(to)
                + ' out of bounds [1, ' + str(self.n) + ']. Skipping call.')
            return
        if frum == to:
            self.__print__('/remote API Error: vertices \'from\' and \'to\' '
                + 'are the same. Skipping call.')
            return
        if not self.graph.has_edge(frum, to):
            self.__print__('/remote API Error: edge (' + str(frum) + ', '
                + str(to) + ') does not exist. Skipping call.')
            return

        status_code, response = self.__request__('remote',
            {'from_vertex': frum, 'to_vertex': to})
        if status_code in [400, 401, 403]:
            self.__print__('/remote API ' + str(status_code) + ' Error: '
                + response['error'])
            return
        elif status_code != 200:
            self.__print__('/remote API ' + str(status_code) + ' Error.')
            return

        self.time = response['time']
        # Scouting is no longer permitted at frum.
        for student in range(self.k + 1):
            self.cant_scout[student].add(frum)
        # Scouting is no longer permitted at to only if bots were remoted.
        if response['bots_remoted'] != 0:
            for student in range(self.k + 1):
                self.cant_scout[student].add(to)

        # Update the number of known bots at both ends of the edge.
        self.bot_count[frum] = 0
        self.bot_count[to] += response['bots_remoted']

        self.__print__('/remote API Call succeeded (edge = '
            + str(frum) + '->' + str(to) + ')! ' + str(response['bots_remoted'])
            + ' bot(s) remoted.')
        return response['bots_remoted']

 
    def end(self):
        status_code, response = self.__request__('end', {})
        if status_code in [400, 401, 403]:
            self.__print__('/end API ' + str(status_code) + ' Error: '
                + response['error'])
            return False
        elif status_code != 200:
            self.__print__('/end API ' + status_code + ' Error.')
            return False

        self.__print__('/end API Call succeeded!')

        self.last_score = response['score']
        self.last_rescued = self.bot_count[self.home]
        self.last_time = self.time

        self.__print__('Score: ' + str(self.last_score))

        print(f"--------------------------------------------------------------")
        print(f"Final_Result: Found {self.last_rescued} Robots at {self.last_time} times")
        print(f"Score: {self.last_score}")
        print(f"--------------------------------------------------------------")
        return True
    
    @property
    def bot_locations(self):
        locations = []
        for index in range(self.n + 1):
            locations.extend([index] * self.bot_count[index])
        return locations

    ### Opens file_name and reads the contents as a weighted edgelist.
    ### Retuns a networkx graph object.
    def __read_graph__(self, file_name):
        with open(file_name, 'r') as f:
            data = json.load(f)
        G = nx.Graph()
        G.add_weighted_edges_from(data['edgelist'])
        return G

    ### Performs a POST request to the proxy server with JSON data.
    ### Returns status code, JSON response.
    def __request__(self, endpoint, data, base_url=None):
        
        # Rate limit to 40 rps.
        delta = time.perf_counter() - self.last_request
        if delta < 1.0 / 40.0:
            time.sleep(1.0 / 40.0 - delta)

        if base_url is None:
            base_url = self.base_url
        url = base_url + endpoint
        response = self.session.post(url, data=data)

        self.last_request = time.perf_counter()
        return response.status_code, response.json()

    ### Prints the message with a prepended timestamp. Logs as well
    ### if this is a submission.
    ### Returns None.
    def __print__(self, msg):
         time_str = datetime.now().strftime('%H:%M:%S')
         line = f'[{time_str}] {msg}'
         print(line)
         if hasattr(self, 'log') and self.log:
            self.log.write(line + '\n')
            self.log.flush()
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='bot client: move all bots home!')
    parser.add_argument('--solver', dest='solver_file', default='solver',
        help='The Python solver to use. Please use the module name; that is, '
            + 'omit ".py".')
    parser.add_argument('--graph', dest='graph', default='Tehran',
    help='Graph file name without .json. Default is Tehran.')

    parser.add_argument('--instance', dest='instance', default=None,
        help='Run one specific instance by instanceName.')

    parser.add_argument('--all-instances', dest='all_instances', action='store_true',
        help='Run all instances of the selected graph.')

    parser.add_argument('--graphs', dest='graphs', default=None,
        help='Comma-separated graph names, without .json. Example: graph1,graph2,graph3')

    parser.add_argument('--all-graphs', dest='all_graphs', action='store_true',
        help='Run all json graphs inside test_graphs folder.')    
    args = parser.parse_args()
    if args.solver_file.endswith('.py'):
        print('The solver should just be the module name; don\'t include .py.')
        sys.exit()
    
    solver = __import__(args.solver_file)


    def get_graph_files(args):
        if args.all_graphs:
            return [
                f[:-5] for f in os.listdir('test_graphs')
                if f.endswith('.json')
            ]

        if args.graphs:
            return [g.strip().replace('.json', '') for g in args.graphs.split(',')]

        return [args.graph.replace('.json', '')]


    def get_instances(graph_name, args):
        graph_path = os.path.join('test_graphs', graph_name + '.json')

        with open(graph_path, 'r', encoding='utf-8') as f:
            graph_data = json.load(f)

        all_instance_names = [inst['instanceName'] for inst in graph_data['instances']]

        if args.instance:
            requested_instances = [
                name.strip()
                for name in args.instance.split(',')
                if name.strip()
            ]

            for name in requested_instances:
                if name not in all_instance_names:
                    print(f"ERROR: Instance '{name}' not found in graph '{graph_name}'.")
                    print("Available instances:")
                    for inst_name in all_instance_names:
                        print(" - " + inst_name)
                    sys.exit(1)

            return requested_instances

        if args.all_instances:
            return all_instance_names

        return [all_instance_names[0]]

    all_results = []
    graph_summaries = []

    for graph_name in get_graph_files(args):
        graph_results = []
        instances = get_instances(graph_name, args)

        print("\n==============================================================")
        print(f"GRAPH: {graph_name} | INSTANCES: {len(instances)}")
        print("==============================================================")

        for instance_name in instances:
            print(f"\n--- Running graph={graph_name}, instance={instance_name} ---")

            client = Client(graph_name=graph_name, instance_name=instance_name)
            solver.solve(client)

            if hasattr(client, 'last_score'):
                result = {
                    'graph': graph_name,
                    'instance': instance_name,
                    'score': client.last_score,
                    'rescued': client.last_rescued,
                    'time': client.last_time
                }

                graph_results.append(result)
                all_results.append(result)

        if graph_results:
            avg_score = sum(r['score'] for r in graph_results) / len(graph_results)
            avg_rescued = sum(r['rescued'] for r in graph_results) / len(graph_results)
            avg_time = sum(r['time'] for r in graph_results) / len(graph_results)

            print("\n---------------- GRAPH AVERAGE ----------------")
            print(f"Graph: {graph_name}")
            print(f"Runs: {len(graph_results)}")
            print(f"Average Score: {avg_score:.4f}")
            print(f"Average Rescued Bots: {avg_rescued:.2f}")
            print(f"Average Time: {avg_time:.2f}")
            graph_summaries.append({
                'graph': graph_name,
                'avg_score': avg_score,
                'avg_rescued': avg_rescued,
                'avg_time': avg_time,
                'runs': len(graph_results)
    })

    if len(graph_summaries) > 1:
        graph_avg_score = sum(g['avg_score'] for g in graph_summaries) / len(graph_summaries)
        graph_avg_rescued = sum(g['avg_rescued'] for g in graph_summaries) / len(graph_summaries)
        graph_avg_time = sum(g['avg_time'] for g in graph_summaries) / len(graph_summaries)

        print("\n================ GRAPH-LEVEL AVERAGE ================")
        print(f"Total Graphs: {len(graph_summaries)}")
        print(f"Average of Graph Scores: {graph_avg_score:.4f}")
        print(f"Average of Graph Rescued Bots: {graph_avg_rescued:.2f}")
        print(f"Average of Graph Times: {graph_avg_time:.2f}")

    if len(all_results) > 1:
        run_avg_score = sum(r['score'] for r in all_results) / len(all_results)
        run_avg_rescued = sum(r['rescued'] for r in all_results) / len(all_results)
        run_avg_time = sum(r['time'] for r in all_results) / len(all_results)

        print("\n================ RUN-LEVEL AVERAGE ================")
        print(f"Total Runs: {len(all_results)}")
        print(f"Average Score Over All Runs: {run_avg_score:.4f}")
        print(f"Average Rescued Bots Over All Runs: {run_avg_rescued:.2f}")
        print(f"Average Time Over All Runs: {run_avg_time:.2f}")