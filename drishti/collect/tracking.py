"""Greedy IoU tracker: links per-frame person boxes into tracks (enough for fixed cameras, slow walkers)."""
from __future__ import annotations


def iou(a, b) -> float:
    """Boxes as (x1, y1, x2, y2)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class IoUTracker:
    def __init__(self, min_iou: float = 0.3, max_age: int = 10):
        self.min_iou, self.max_age = min_iou, max_age
        self.tracks: dict[int, dict] = {}   # id -> {"box", "age"}
        self._next = 0

    def update(self, boxes) -> list[int]:
        """Assign a track id to each box (same order). Unmatched boxes start new tracks."""
        pairs = sorted(((iou(t["box"], b), tid, i) for tid, t in self.tracks.items() for i, b in enumerate(boxes)),
                       reverse=True)
        ids: list[int | None] = [None] * len(boxes)
        used: set[int] = set()
        for score, tid, i in pairs:
            if score < self.min_iou:
                break
            if tid in used or ids[i] is not None:
                continue
            ids[i] = tid
            used.add(tid)
        for i, b in enumerate(boxes):
            if ids[i] is None:
                ids[i] = self._next
                self._next += 1
            self.tracks[ids[i]] = {"box": tuple(b), "age": 0}
        for tid in list(self.tracks):
            if tid not in ids:
                self.tracks[tid]["age"] += 1
                if self.tracks[tid]["age"] > self.max_age:
                    del self.tracks[tid]
        return ids
