"""Small multi-person tracker.

Follows the main idea of ByteTrack: match confident detections first, then use
the weak ones to keep existing tracks alive through partial occlusion. Matching
is greedy on overlap, and motion is a smoothed constant velocity.
"""

from dataclasses import dataclass, field

import numpy as np


def iou_matrix(a, b):
    """Overlap between every box in a and every box in b."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = (bottom_right - top_left).clip(0).prod(axis=2)
    area_a = (a[:, 2:4] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:4] - b[:, :2]).prod(axis=1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def greedy_match(scores, minimum):
    """Pair rows with columns, best score first."""
    pairs = []
    scores = scores.copy()
    while scores.size and scores.max() >= minimum:
        row, col = np.unravel_index(scores.argmax(), scores.shape)
        pairs.append((int(row), int(col)))
        scores[row, :] = -1
        scores[:, col] = -1
    return pairs


@dataclass
class Track:
    id: int
    box: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    hits: int = 1
    missed: int = 0

    def predicted(self):
        return self.box + self.velocity * (self.missed + 1)

    def update(self, box):
        step = (box - self.box) / (self.missed + 1)
        self.velocity = step if self.hits == 1 else 0.7 * self.velocity + 0.3 * step
        self.box = box
        self.hits += 1
        self.missed = 0


class Tracker:
    def __init__(self, high=0.45, match_iou=0.2, weak_iou=0.4, max_missed=20, min_hits=3):
        self.high = high
        self.match_iou = match_iou
        self.weak_iou = weak_iou
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.tracks = []
        self.next_id = 1

    def _match(self, tracks, boxes, minimum):
        predicted = np.array([t.predicted() for t in tracks]).reshape(-1, 4)
        pairs = greedy_match(iou_matrix(predicted, boxes), minimum)
        for row, col in pairs:
            tracks[row].update(boxes[col].astype(float))
        rows = {row for row, _ in pairs}
        cols = {col for _, col in pairs}
        return (
            [t for i, t in enumerate(tracks) if i not in rows],
            [i for i in range(len(boxes)) if i not in cols],
        )

    def update(self, detections):
        """Take (N, 5) detections and return the confirmed, visible tracks."""
        strong = detections[detections[:, 4] >= self.high][:, :4]
        weak = detections[detections[:, 4] < self.high][:, :4]

        unmatched, new = self._match(self.tracks, strong, self.match_iou)
        lost, _ = self._match(unmatched, weak, self.weak_iou)

        for track in lost:
            track.missed += 1
        for index in new:
            self.tracks.append(Track(self.next_id, strong[index].astype(float)))
            self.next_id += 1

        self.tracks = [
            t
            for t in self.tracks
            if t.missed <= (self.max_missed if t.hits >= self.min_hits else 2)
        ]
        return [t for t in self.tracks if t.missed == 0 and t.hits >= self.min_hits]

    @property
    def active_ids(self):
        return {t.id for t in self.tracks}
