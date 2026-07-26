# Lost Robots Retrieval — 5 Robots in a 100-Node Graph

**Author:** Alireza Nazari

A solver for the *Lost Robots Retrieval* problem (پروژه بازیابی ربات‌های گمشده), a
project for the **Advanced Algorithms** course. A number of rescue robots are
stranded somewhere in a weighted city graph. A team of student scouts can report
whether a robot is at a given vertex — but some students **lie** at fixed
vertices. The goal is to bring **every robot home** while spending as little
total time (edge weight + scouting time) as possible, despite the noisy reports.

---

## The Problem

You are given a weighted, undirected graph representing a city:

- `n` vertices (typically **100**), `m` weighted edges.
- A designated **home** vertex.
- `l` robots (bots) hidden at unknown vertices (typically **5**).
- `k` student scouts (e.g. **40**), each of whom lies at a fixed, private set of
  vertices — **at most half** of the vertices a student can be asked about.
- A scouting time cost `s` per vertex-report.

Three actions are available through the `Client`:

| Action | Meaning | Cost |
| --- | --- | --- |
| `scout(v, students)` | Ask a group of students whether a robot is at vertex `v`. Each returns a boolean (possibly a lie). | `scout_time` per student |
| `remote(u, v)` | Teleport **all** robots currently at `u` across the edge `u→v` (they merge with whatever is carried). Its return value — the number of robots moved — is always **truthful**. | edge weight `w(u,v)` |
| `end()` | Terminate the rescue and receive the score. | — |

A robot is "home" once it has been `remote`d onto the home vertex. Lies can cost
**time**, never a robot: the algorithm is guaranteed to recover every bot.

---

## Solver Strategy (`solver.py`)

The solver is a **decide → act → learn** loop built around five ideas:

1. **Two-stage scouting.** Scouting is cheap (`~ n·k`), so every non-home vertex
   is first scouted by a small group of students. Only vertices whose calibrated
   posterior stays *uncertain* get escalated to the full student body. On easy
   instances this roughly halves the scouting bill; on heavily-lied graphs
   everything escalates automatically. All scouting happens **before** any
   `remote`, so vertices are never blocked when we need them.

2. **Probabilistic lie filter.** Each student `s` is assigned a vote weight
   `w_s = log((1 − p_s) / p_s)` from an estimate of their lie rate `p_s`, and
   each vertex is scored by weighted log-odds:

   ```
   logit(v) = log(prior-odds) + Σ_s (±w_s)      # + if "bot", − if "empty"
   ```

   `p_s` blends two evidence sources:
   - **Anchors (strong).** Every `remote` return value is lie-free ground truth.
     Carry arithmetic (`own = moved − carried`) reveals the *true* content of
     every vertex we remote from — exposing exactly who lied there.
   - **Consensus (weak).** EM-style agreement with the current top candidates.

   Weights are recomputed after every `remote`, so even a failed probe sharpens
   the ranking of the remaining candidates.

3. **Shortest-path tree.** A single Dijkstra from `home` gives the delivery path
   for every vertex.

4. **Unified action rule.** For each unresolved vertex, pick the first edge
   minimizing `w(e) + P(v)·dist_home(head(e))`. For near-certain candidates this
   is the shortest-path-home edge; for doubtful ones it degrades to the cheapest
   incident edge — a minimal-cost probe. Vertices with `P ≥ 0.9` are delivered
   as a batch (deepest first, so robots merge on shared path suffixes); otherwise
   the single vertex maximizing `P(v) / expected-cost` is probed. A wrong guess
   is exposed by the first hop (`moved == 0`) for the price of one edge and
   immediately becomes an anchor.

5. **Guaranteed recovery.** The loop runs until every robot is home or every
   vertex is provably empty.

The solver is defensive about the `Client` interface — it accepts the graph as a
JSON edgelist, a NetworkX graph, or a dict-of-dicts, and normalizes `scout` /
`remote` return shapes — so it works against the course client and the bundled
local server alike.

---

## Repository Layout

```
.
├── solver.py         # the solver (entry point: solve(client); aliases main/run)
├── client.py         # course-style stateful client that talks to the server
├── local_server.py   # Flask server that hosts a rescue instance locally
├── logger.py         # per-run logging helper used by the solver
├── test_graphs/      # 20+ benchmark graphs (JSON edgelists with instances)
└── logs/             # per-run logs (git-ignored)
```

### Graph format

Each file in `test_graphs/` is JSON:

```json
{
  "city": "my_graph",
  "vertices": 100,
  "students": 40,
  "scoutTime": 1,
  "edgelist": [[1, 39, 2067], [1, 43, 686], ...],
  "instances": [{ "instanceName": "...", "home": ..., "bots": [...], ... }]
}
```

---

## Running It

### Requirements

- Python 3
- `flask`, `networkx`, `requests`

```bash
pip install flask networkx requests
```

### 1. Start the local server

```bash
python local_server.py
# serves the rescue API at http://127.0.0.1:5000/api/
```

### 2. Run the solver against a graph (in a second terminal)

```bash
# default graph (Tehran)
python client.py --solver solver

# a specific graph from test_graphs/ (omit the .json)
python client.py --solver solver --graph Alireza_Nazari_graph

# several graphs, or every graph in test_graphs/
python client.py --solver solver --graphs Tehran,Graph_Azadi
python client.py --solver solver --all-graphs

# a specific instance within a graph
python client.py --solver solver --graph Tehran --instance <instanceName>
python client.py --solver solver --graph Tehran --all-instances
```

The client calls `solver.solve(client)`, which scouts, delivers all robots, and
prints a summary. On finishing it reports the number of robots rescued, the
elapsed time, and the score. Detailed per-action logs are written to `logs/`.

---

## Client API (used by the solver)

After `client.start()`, the client exposes:

| Attribute | Meaning |
| --- | --- |
| `n` | number of vertices |
| `home` | home vertex index |
| `k` | number of students |
| `l` / `bots` | number of robots |
| `time` | elapsed time so far |
| `cant_scout` | per-student sets of forbidden-to-scout vertices |
| `scout(v, students)` | boolean report per student |
| `remote(u, v)` | number of robots moved across `u→v` (truthful) |
| `end()` | end the rescue, return the score |

---

## Notes

- `logs/` and `__pycache__/` are git-ignored; benchmark output is not committed.
- The solver degrades gracefully if `logger.py` is absent (logging simply
  prints to stdout).
