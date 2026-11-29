from dataclasses import dataclass, field

from veh.data import classes
from veh.detector import track_score


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0


def anchor(rect):
    return ((rect[0] + rect[2]) / 2, rect[3])


@dataclass
class Track:
    id: int
    box: list
    t: float
    votes: list = field(default_factory=lambda: [0.0] * len(classes))
    velocity: list = field(default_factory=lambda: [0.0] * 4)
    hits: int = 0

    @property
    def cls(self):
        return self.votes.index(max(self.votes))

    def update(self, det, t):
        dt = t - self.t
        if dt > 0:
            self.velocity = [
                0.35 * v + 0.65 * (b - a) / dt for v, a, b in zip(self.velocity, self.box, det["box"])
            ]
        self.box = det["box"]
        self.t = t
        self.hits += 1
        self.votes[det["cls"]] += det["score"]


class Tracker:
    def __init__(self, high=track_score):
        self.tracks = {}
        self.next_id = 1
        self.high = high

    def update(self, detections, t):
        self.tracks = {k: tr for k, tr in self.tracks.items() if t - tr.t <= 0.8}
        free = set(self.tracks)
        matched = []
        high = [d for d in detections if d["score"] >= self.high]
        low = [d for d in detections if 0.12 <= d["score"] < self.high]
        for pool, gate in [(high, 0.18), (low, 0.28)]:
            pairs = []
            for k in sorted(free):
                tr = self.tracks[k]
                dt = min(t - tr.t, 0.4)
                predicted = [a + dt * v for a, v in zip(tr.box, tr.velocity)]
                for j, d in enumerate(pool):
                    overlap = max(iou(predicted, d["box"]), 0.85 * iou(tr.box, d["box"]))
                    if overlap >= gate:
                        cost = 1 - overlap + 0.06 * (tr.cls != d["cls"])
                        pairs.append((cost, k, j))
            taken = set()
            for _, k, j in sorted(pairs):
                if k in free and j not in taken:
                    self.tracks[k].update(pool[j], t)
                    free.remove(k)
                    taken.add(j)
                    matched.append(self.tracks[k])
            if pool is high:
                for j, d in enumerate(pool):
                    if j not in taken:
                        tr = Track(self.next_id, d["box"], t)
                        tr.update(d, t)
                        self.tracks[tr.id] = tr
                        self.next_id += 1
                        matched.append(tr)
        return matched


class Counter:
    def __init__(self, line, band=0.008):
        self.a, self.b = line
        self.dx = self.b[0] - self.a[0]
        self.dy = self.b[1] - self.a[1]
        self.length = (self.dx**2 + self.dy**2) ** 0.5
        if self.length == 0:
            raise ValueError("the line needs two distinct points")
        self.band = band
        self.previous = {}
        self.counted = set()
        self.events = []

    def update(self, k, cls, rect, t, hits=2):
        if k in self.counted:
            return
        x, y = anchor(rect)
        distance = (self.dx * (y - self.a[1]) - self.dy * (x - self.a[0])) / self.length
        if abs(distance) < self.band:
            return
        prior = self.previous.get(k)
        self.previous[k] = (x, y, distance)
        if prior is None or prior[2] * distance >= 0 or hits < 2:
            return
        px, py, pd = prior
        frac = pd / (pd - distance)
        ix, iy = px + frac * (x - px), py + frac * (y - py)
        along = ((ix - self.a[0]) * self.dx + (iy - self.a[1]) * self.dy) / self.length**2
        if 0 <= along <= 1:
            self.counted.add(k)
            self.events.append({"id": k, "cls": cls, "direction": int(distance > 0), "t": t})


def counts(events):
    table = [[0, 0] for _ in classes]
    for e in events:
        table[e["cls"]][e["direction"]] += 1
    return table
