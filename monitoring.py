"""Small single-worker monitor for a numerical classifier."""
from collections import deque
from threading import RLock
import numpy as np


def reference(matrix):
    """Five equal-frequency bins, collapsing repeated cut points."""
    result = []
    for column in np.asarray(matrix).T:
        cuts = np.unique(np.quantile(column, [.2, .4, .6, .8]))
        cuts = cuts[cuts < column.max()]
        if not cuts.size:
            cuts = [column[0]]
        result.append({"cuts": list(cuts), "prob": proportions(column, cuts).tolist()})
    return result


def proportions(column, cuts):
    counts = np.bincount(np.searchsorted(cuts, column), minlength=len(cuts) + 1)
    return (counts + .5) / (counts.sum() + .5 * len(counts))


def drift(matrix, baseline):
    result = []
    for column, ref in zip(np.asarray(matrix).T, baseline, strict=True):
        p = np.asarray(ref["prob"])
        q = proportions(column, ref["cuts"])
        result.append(float(np.sum((q-p) * np.log(q/p))))
    return result


class Monitor:
    def __init__(self, names, baseline, window=500):
        self.lock = RLock()
        self.names = names
        self.baseline = baseline
        self.window = window
        self.rows = []
        self.requests = deque(maxlen=window)
        self.total = self.failures = self.streak = self.windows = 0
        self.psi = {}
        self.history = deque(maxlen=60)

    def record(self, status, ms, values=None):
        with self.lock:
            self.total += 1
            self.failures += int(status >= 400)
            self.requests.append((ms, status >= 400))
            if values is not None and status < 400:
                self.rows.append(values)
                if len(self.rows) == self.window:
                    self.psi = dict(zip(self.names, drift(self.rows, self.baseline), strict=True))
                    self.windows += 1
                    self.rows.clear()
                    shifted = sum(x >= .25 for x in self.psi.values())
                    self.streak = self.streak + 1 if shifted >= 3 else 0
            if self.total % 25 == 0:
                self.history.append(self.summary())

    def summary(self):
        latency, errors = zip(*self.requests) if self.requests else ([0], [0])
        return dict(total=self.total, errors=self.failures,
                    error_pct=round(100 * float(np.mean(errors)), 2),
                    p95_ms=round(float(np.percentile(latency, 95)), 3),
                    p50_ms=round(float(np.median(latency)), 3))

    def snapshot(self):
        with self.lock:
            return dict(**self.summary(), history=list(self.history), psi=self.psi.copy(),
                        processed=len(self.rows), window=self.window, windows=self.windows,
                        streak=self.streak, investigate=self.streak >= 2)
