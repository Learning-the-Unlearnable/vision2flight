"""Inject an obstacle after planning. Only physics and sensors see its pose."""
import numpy as np


class Blockage:
    def __init__(self, ref, start=50, duration=150):
        self.start = start
        self.end = start + duration
        # Find a sufficiently long approach, including on winding courses.
        for i in range(start, len(ref)-80):
            ahead = ref[i+50:i+81, :3]
            valid = np.flatnonzero(np.linalg.norm(ahead-ref[i, :3], axis=1) >= .84)
            if valid.size:
                self.start = i
                self.end = i + duration
                self.point = ahead[valid[0]].copy()
                return
        raise ValueError("No suitable approach for the obstacle")

    def update(self, sim, tick):
        if tick == self.start:
            sim.set_block(self.point)
        if tick == self.end:
            sim.set_block()
