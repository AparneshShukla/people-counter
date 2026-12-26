"""Count people crossing a line, in both directions."""

import numpy as np


class LineCounter:
    """Counts a crossing once a person is clearly on the other side.

    The line runs from start to end. Moving from its left side to its right
    side, seen while travelling from start to end, is "in". The margin (pixels)
    is a dead zone around the line, so somebody pausing on it is not counted
    again and again.
    """

    def __init__(self, start, end, margin=12, flip=False):
        self.start = np.array(start, dtype=float)
        self.end = np.array(end, dtype=float)
        self.vector = self.end - self.start
        self.length = float(np.hypot(*self.vector))
        if self.length == 0:
            raise ValueError("The line needs two different points")
        self.margin = margin
        self.flip = flip
        self.last = {}  # track id -> (signed distance, position along the line)
        self.total_in = 0
        self.total_out = 0

    def _locate(self, point):
        offset = np.asarray(point, dtype=float) - self.start
        distance = (self.vector[0] * offset[1] - self.vector[1] * offset[0]) / self.length
        along = float(offset @ self.vector) / self.length**2
        return distance, along

    def update(self, track_id, point):
        """Return "in", "out" or None for this person's new position."""
        distance, along = self._locate(point)
        if abs(distance) < self.margin:
            return None

        previous = self.last.get(track_id)
        self.last[track_id] = (distance, along)
        if previous is None or (previous[0] > 0) == (distance > 0):
            return None

        # Where did the path meet the line? Ignore it if beyond either end.
        share = abs(previous[0]) / (abs(previous[0]) + abs(distance))
        meeting = previous[1] + share * (along - previous[1])
        if not 0 <= meeting <= 1:
            return None

        went_in = (distance > 0) != self.flip
        if went_in:
            self.total_in += 1
            return "in"
        self.total_out += 1
        return "out"

    def forget(self, active_ids):
        """Drop people the tracker has given up on."""
        self.last = {k: v for k, v in self.last.items() if k in active_ids}
