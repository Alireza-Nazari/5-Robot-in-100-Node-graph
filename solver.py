"""
solver.py — Lost Robots Retrieval (پروژه بازیابی ربات‌های گمشده)

Strategy (v2)
-------------
1) TWO-STAGE SCOUTING: scout every non-home vertex with a first group of
   students; only vertices whose calibrated posterior stays uncertain get
   the remaining students too. Information is cheap (scout cost ~ n*k <<
   alpha and << one edge weight), but on easy instances this halves the
   scouting bill. All scouting happens BEFORE any Remote, so
   `forbidden_scouts` never hurts us.

2) PROBABILISTIC LIE FILTER: each student lies at fixed vertices (at most
   half of them). We estimate each student's lie rate p_s and score vertices
   by weighted log-odds votes, w_s = log((1-p_s)/p_s):
       logit(v) = log(prior-odds) + sum_s (+w_s if "bot" else -w_s)
   p_s blends two sources:
     - ANCHORS (strong): every Remote return value is lie-free ground truth.
       Carry arithmetic (own = moved - carried) reveals the true content of
       every vertex we ever remote from, exposing exactly who lied there.
     - CONSENSUS (weak): EM-style agreement with the current top candidates.
   After every Remote the weights are recomputed, so each probe — even a
   failed one — sharpens the ranking of the remaining candidates.

3) SHORTEST-PATH TREE (Dijkstra from home) for all deliveries.

4) UNIFIED ACTION RULE: for every unresolved vertex v pick its best first
   edge e = argmin [ w(e) + P(v) * dist_home(head(e)) ]  — for near-certain
   candidates that is the shortest-path edge; for doubtful ones it degrades
   to the cheapest incident edge (a minimal-cost probe).
     - all vertices with P >= 0.9 are delivered as a batch, deepest first,
       so robots merge on shared path suffixes (Remote moves ALL robots);
     - otherwise the single vertex maximizing P(v)/expected-cost is probed.
   A wrong guess is exposed by the first hop (moved == 0) for the price of
   one edge and immediately becomes an anchor.

5) GUARANTEED RECOVERY: the loop continues until every robot is home or
   every vertex is provably empty — lies can cost time, never a robot.
"""

import heapq
import math

try:
    from logger import RunLog
except ImportError:      # solver still works if logger.py isn't shipped along
    class RunLog:
        path = "(logging disabled — logger.py not found)"

        def write(self, msg, echo=True):
            if echo:
                print(msg)

        def scout(self, *args, **kwargs):
            pass

        def remote(self, *args, **kwargs):
            pass

        def summary(self, delivered, n_bots, time_now, result):
            print(f"SUMMARY delivered={delivered}/{n_bots} "
                  f"time={time_now} end() -> {result}")

        def close(self):
            pass


# --------------------------------------------------------------------------
# helpers to stay compatible with the course Client
# --------------------------------------------------------------------------

def _build_adj(client):
    """Return adjacency dict {u: {v: weight}} from whatever client exposes."""
    n = int(client.n)
    adj = {v: {} for v in range(1, n + 1)}

    def add(u, v, w):
        u, v, w = int(u), int(v), float(w)
        adj[u][v] = w
        adj[v][u] = w

    G = getattr(client, "G", None)
    if G is None:
        G = getattr(client, "graph", None)

    # raw JSON-style dict with an edgelist
    if isinstance(G, dict) and "edgelist" in G:
        for u, v, w in G["edgelist"]:
            add(u, v, w)
        return adj

    # networkx-style graph or dict-of-dicts adjacency
    try:
        node_iter = G.adj.items() if hasattr(G, "adj") else G.items()
        for u, nbrs in node_iter:
            for v, d in nbrs.items():
                w = d.get("weight", 1) if isinstance(d, dict) else d
                add(u, v, w)
        return adj
    except Exception:
        raise RuntimeError("Cannot read the graph from client.G / client.graph")


def _scout(client, vertex, students):
    """Normalize scout output to {student(int): bool}."""
    rep = client.scout(vertex, students)
    if isinstance(rep, dict) and "reports" in rep:
        rep = rep["reports"]
    out = {}
    if isinstance(rep, dict):
        for key, val in rep.items():
            out[int(key)] = bool(val)
    elif isinstance(rep, (list, tuple)):
        for s, val in zip(students, rep):
            out[int(s)] = bool(val)
    return out


def _remote(client, u, v):
    """Normalize remote output to an int (# robots moved)."""
    res = client.remote(u, v)
    if isinstance(res, dict):
        res = res.get("bots_remoted", res.get("moved", 0))
    return int(res or 0)


def _bot_count(client):
    b = getattr(client, "bots", None)
    if isinstance(b, (list, tuple, set)):
        return len(b)
    if b is None:
        return 5
    return int(b)


def _dijkstra(adj, source):
    dist = {source: 0.0}
    parent = {source: None}
    pq = [(0.0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, math.inf):
            continue
        for v, w in adj[u].items():
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, parent


# --------------------------------------------------------------------------
# phase 1 — scouting
# --------------------------------------------------------------------------

def _two_stage_scout(client, students, n_bots, log=None):
    """Scout every vertex with a small first group of students; escalate to
    the full group only where the posterior stays uncertain.

    The escalation test uses a self-tuned UNIFORM lie rate (no per-student
    weighting here: with few reports per student that would overfit).
    On graphs with mild lying this cuts the scouting bill by ~40-60%;
    on heavily-lied graphs everything escalates automatically.
    """
    n, home = int(client.n), int(client.home)
    # cant_scout may be a flat set OR (official Client) a list of per-student
    # sets — normalize to one flat set of blocked vertices
    raw = getattr(client, "cant_scout", None) or []
    forbidden = set()
    for item in raw:
        if isinstance(item, (set, frozenset, list, tuple)):
            forbidden |= set(item)
        else:
            forbidden.add(item)
    k = len(students)
    h1 = k if k <= 8 else max(8, (2 * k) // 5)
    group_a, group_b = students[:h1], students[h1:]

    reports = {}
    for v in range(1, n + 1):
        if v == home or v in forbidden:
            continue
        try:
            rep = _scout(client, v, group_a)
        except Exception:
            continue  # vertex not scoutable -> skip
        reports[v] = rep
        if log:
            log.scout(v, len(group_a), sum(rep.values()),
                      getattr(client, "time", "?"))

    ambiguous = []
    p_hat = 0.0
    if group_b and reports:
        # global lie-rate estimate: almost all vertices are empty, so the
        # mean positive fraction is roughly the lie rate itself
        frac = (sum(sum(r.values()) for r in reports.values())
                / (h1 * len(reports)))
        share = n_bots / max(len(reports), 1)
        p_hat = (frac - share) / max(1.0 - 2.0 * share, 0.5)
        p_hat = min(max(p_hat, 0.15), 0.45)
        w = math.log((1.0 - p_hat) / p_hat)
        prior = min(max(share, 1e-4), 0.5)
        offset = math.log(prior / (1.0 - prior))
        conf = math.log(0.995 / 0.005)   # escalate unless P outside (.005,.995)
        for v, rep in reports.items():
            margin = sum(1 if r else -1 for r in rep.values())
            if abs(offset + w * margin) < conf:
                ambiguous.append(v)
        # heavy lying -> small w -> |LLR| rarely clears the bar -> everything
        # escalates and we fall back to full-information scouting.
        for v in ambiguous:
            try:
                rep = _scout(client, v, group_b)
            except Exception:
                continue
            reports[v].update(rep)
            if log:
                log.scout(v, len(group_b), sum(rep.values()),
                          getattr(client, "time", "?"))
    if log:
        log.write(f"[solver] scouted {len(reports)} vertices with "
                  f"{len(group_a)} students "
                  f"({len(ambiguous)} escalated to all {k}, "
                  f"lie-rate est {p_hat:.2f})")
    return reports


# --------------------------------------------------------------------------
# phase 2 — lie filtering with ground-truth anchors
# --------------------------------------------------------------------------

def _compute_weights(reports, truth_known, students, bots_left, rounds=3):
    """Per-student vote weights w_s = log((1-p_s)/p_s).

    p_s blends lie-rate evidence from ANCHORS (vertices whose true content
    was revealed by a Remote; weight 1.0 per sample) and from CONSENSUS with
    the current top candidates (weight 0.25 per sample), on a Beta prior.
    """
    lies_anchor = {s: 0.0 for s in students}
    seen_anchor = {s: 0.0 for s in students}
    for v, has_bot in truth_known.items():
        rep = reports.get(v)
        if not rep:
            continue
        for s, r in rep.items():
            seen_anchor[s] += 1.0
            if r != has_bot:
                lies_anchor[s] += 1.0

    unanchored = [v for v in reports if v not in truth_known]
    weights = {s: 1.0 for s in students}
    for _ in range(rounds):
        score = {v: sum(weights[s] * (1.0 if r else -1.0)
                        for s, r in reports[v].items())
                 for v in unanchored}
        top = set(sorted(unanchored, key=score.get,
                         reverse=True)[:max(bots_left, 1)])
        for s in students:
            dis = n_cons = 0
            for v in unanchored:
                r = reports[v].get(s)
                if r is None:
                    continue
                n_cons += 1
                if r != (v in top):
                    dis += 1
            p = ((lies_anchor[s] + 0.25 * dis + 1.0)
                 / (seen_anchor[s] + 0.25 * n_cons + 2.5))
            # true lie rate is guaranteed <= 1/2, so never flip a student's
            # vote (a negative weight would just amplify estimation noise)
            p = min(max(p, 0.02), 0.5)
            weights[s] = math.log((1.0 - p) / p)
    return weights


def _posteriors(reports, weights, remaining, bots_left):
    """P(robot at v) for every unresolved vertex, from weighted log-odds."""
    prior = min(max(bots_left / max(len(remaining), 1), 1e-4), 0.5)
    offset = math.log(prior / (1.0 - prior))
    post = {}
    for v in remaining:
        logit = offset + sum(weights[s] * (1.0 if r else -1.0)
                             for s, r in reports.get(v, {}).items())
        logit = min(max(logit, -40.0), 40.0)
        post[v] = 1.0 / (1.0 + math.exp(-logit))
    return post


# --------------------------------------------------------------------------
# phase 3 — movement
# --------------------------------------------------------------------------

def _best_first_edge(v, p_v, adj, dist):
    """First hop minimizing  w(edge) + P(bot) * dist_home(head).

    P ~ 1  -> the shortest-path-home edge (we will carry the robot anyway);
    P ~ 0  -> the cheapest incident edge (a minimal-price probe).
    Returns (expected_cost, head_vertex).
    """
    best_cost, best_head = math.inf, None
    for head, w in adj[v].items():
        cost = w + p_v * dist.get(head, math.inf)
        if cost < best_cost:
            best_cost, best_head = cost, head
    return best_cost, best_head


def _walk(client, start, first_hop, parent, home, remoted, truth_known,
          adj, log=None):
    """
    Remote start->first_hop, then follow the shortest-path tree home.
    A wrong guess is exposed by the first hop (moved == 0) after one edge.
    Carry arithmetic anchors the true content of every source vertex:
        own(u) = moved(u) - robots_carried_in  -> lie-free ground truth.
    Returns robots delivered to home by this walk.
    """
    carry = 0
    u, nxt = start, first_hop
    while True:
        moved = _remote(client, u, nxt)
        remoted.add(u)
        if u not in truth_known:            # don't overwrite prior anchors
            truth_known[u] = (moved - carry) > 0
        if log:
            log.remote(u, nxt, adj[u][nxt], moved,
                       getattr(client, "time", "?"))
        if moved == 0:
            return 0        # only possible on the first hop: wrong guess
        carry = moved
        if nxt == home:
            return moved
        u, nxt = nxt, parent[nxt]


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def solve(client):
    try:
        client.start()
    except Exception:
        pass  # client may already be started by Client.py

    n = int(client.n)
    home = int(client.home)
    k = int(client.k)
    n_bots = _bot_count(client)
    students = list(range(1, k + 1))

    log = RunLog()
    log.write(f"[solver] n={n} home={home} students={k} bots={n_bots}")

    adj = _build_adj(client)
    dist, parent = _dijkstra(adj, home)

    # ---- scout first (before any Remote can block vertices) ---------------
    reports = _two_stage_scout(client, students, n_bots, log)

    # ---- decide / act / learn loop ----------------------------------------
    remoted = set()          # provably-empty vertices (every Remote source)
    truth_known = {}         # vertex -> True/False, anchored by Remotes
    delivered = 0

    while delivered < n_bots:
        remaining = [v for v in range(1, n + 1)
                     if v != home and v not in remoted]
        if not remaining:
            break
        bots_left = n_bots - delivered

        weights = _compute_weights(reports, truth_known, students, bots_left)
        post = _posteriors(reports, weights, remaining, bots_left)

        sure = sorted(remaining, key=post.get, reverse=True)[:bots_left]
        sure = [v for v in sure if post[v] >= 0.9]
        if sure:
            # deliver the near-certain batch, deepest first (paths merge)
            for v in sorted(sure, key=lambda x: dist.get(x, 0.0),
                            reverse=True):
                if v in remoted or delivered >= n_bots:
                    continue
                _, head = _best_first_edge(v, post[v], adj, dist)
                got = _walk(client, v, head, parent, home,
                            remoted, truth_known, adj, log)
                delivered += got
                log.write(f"[solver] deliver {v} (P={post[v]:.2f}): "
                          f"+{got} robot(s), total {delivered}")
            continue   # anchors changed -> recompute weights and ranking

        # nobody is near-certain: probe the best value-for-money vertex
        best_v, best_util, best_head = None, -1.0, None
        for v in remaining:
            cost, head = _best_first_edge(v, post[v], adj, dist)
            util = max(post[v], 1e-6) / cost
            if util > best_util:
                best_v, best_util, best_head = v, util, head
        got = _walk(client, best_v, best_head, parent, home,
                    remoted, truth_known, adj, log)
        delivered += got
        log.write(f"[solver] probe {best_v} (P={post[best_v]:.2f}): "
                  f"+{got} robot(s), total {delivered}")

    # ---- finish ------------------------------------------------------------
    result = None
    try:
        result = client.end()
    except Exception:
        pass
    log.summary(delivered, n_bots, getattr(client, "time", "?"), result)
    log.write(f"[solver] log saved to {log.path}")
    log.close()
    return result


# common alternative entry-point names used by course Clients
main = solve
run = solve

if __name__ == "__main__":
    # fallback: try to run against the course Client directly
    try:
        from Client import Client  # provided by the course
        solve(Client())
    except ImportError:
        print("Run through the course Client:  python Client.py --solver solver")
