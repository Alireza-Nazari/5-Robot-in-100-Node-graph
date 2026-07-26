"""
logger.py — run logging for the Lost Robots Retrieval solver.

Every run creates logs/run_<timestamp>.log next to this file, recording:
  - every Scout   (vertex, #students, positive reports, elapsed time)
  - every Remote  (edge, cost, robots moved, elapsed time)
  - phase messages and the final summary (ops counts + total cost per type),
    which is exactly what the report's time-cost analysis section needs.
"""

import os
import datetime


class RunLog:
    def __init__(self, directory=None, name=None):
        directory = directory or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "logs")
        os.makedirs(directory, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"run_{name + '_' if name else ''}{stamp}.log"
        self.path = os.path.join(directory, filename)
        i = 1
        while os.path.exists(self.path):  # never overwrite a previous run
            self.path = os.path.join(directory, f"{filename[:-4]}_{i}.log")
            i += 1
        self._f = open(self.path, "w", encoding="utf-8")
        # per-operation counters (for the report's time-cost analysis)
        self.n_scouts = 0
        self.scout_cost = 0
        self.n_remotes = 0
        self.remote_cost = 0
        self.write(f"# run started {datetime.datetime.now().isoformat()}")

    def write(self, msg, echo=True):
        """Free-form line; echo=True also prints it to the console."""
        self._f.write(msg + "\n")
        self._f.flush()
        if echo:
            print(msg)

    def scout(self, vertex, n_students, positives, time_now):
        self.n_scouts += 1
        self.scout_cost += n_students
        self.write(f"SCOUT  v={vertex:<4} students={n_students:<3} "
                   f"positive={positives:<3} time={time_now}", echo=False)

    def remote(self, u, v, weight, moved, time_now):
        self.n_remotes += 1
        self.remote_cost += weight
        self.write(f"REMOTE {u:>4} -> {v:<4} cost={weight:<7} "
                   f"moved={moved:<2} time={time_now}", echo=False)

    def summary(self, delivered, n_bots, time_now, result):
        self.write("-" * 60)
        self.write(f"SUMMARY delivered={delivered}/{n_bots} time={time_now}")
        self.write(f"  scouts : {self.n_scouts:>5} ops, total cost {self.scout_cost}")
        self.write(f"  remotes: {self.n_remotes:>5} ops, total cost {self.remote_cost}")
        self.write(f"  end() -> {result}")

    def close(self):
        self._f.close()
