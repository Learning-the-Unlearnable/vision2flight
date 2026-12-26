"""Simulate delayed planner messages with revised local waypoints."""
import numpy as np


class RollingPlan:
    def __init__(self, source):
        self.source = source
        self.next_tick = 0
        self.count = 0

    def poll(self, tick, index):
        if tick < self.next_tick:
            return None
        points = self.source[index:index+121].copy()
        final = index+len(points) == len(self.source)
        self.count += 1
        self.next_tick = tick + (145 if self.count % 5 == 0 else 80)
        if final:
            self.next_tick = np.inf
        # A later message changes part of the previous preview. Preserve the
        # splice position and tangent, and return to the nominal ring sequence.
        if self.count > 1 and len(points) >= 81:
            axis = 1 if abs(points[0, 3]) > abs(points[0, 4]) else 0
            phase = np.linspace(0, np.pi, 81)
            offset = (-1)**self.count * .14 * np.sin(phase)**2
            points[:81, axis] += offset
            points[:81, axis+3] += np.gradient(offset, .02)
        return points, final
