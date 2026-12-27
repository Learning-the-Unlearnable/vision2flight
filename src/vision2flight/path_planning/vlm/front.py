"""Ring measurements and waypoint rays from the body-mounted front camera."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .tool import Frame
from ...simulation.rings import COLORS


@dataclass(frozen=True)
class FrontFrame(Frame):
    def path(self, points):
        if len(points) != 4:
            raise ValueError("Expected four predictions")
        path = [self.origin]
        h, w = self.depth.shape
        for x, y, d in points:
            if not (isinstance(x, int) and isinstance(y, int) and
                    0 <= x < w and 0 <= y < h and 0 < d <= 9):
                raise ValueError("Invalid pixel or distance")
            ray = self.ray((x, y))
            limit = float(self.depth[y, x])*np.linalg.norm(ray) - .28
            if not np.isfinite(limit) or limit <= .12:
                raise ValueError("Invalid depth or insufficient clearance")
            point = self.eye + ray * (min(d, limit)/np.linalg.norm(ray))
            if np.linalg.norm(point-path[-1]) >= .1:
                path.append(point)
        return np.asarray(path)

    @cached_property
    def rims(self):
        rims = {}
        h, w = self.depth.shape
        for name, color in COLORS.items():
            y, x = np.where((self.rgb == color).all(axis=2))
            if len(x) < 10:
                continue
            # Fit in camera space so oblique or partially clipped hoops stay usable.
            cloud = np.column_stack(((x-w/2)/self.focal, (y-h/2)/self.focal,
                                     np.ones_like(x)))*self.depth[y, x, None]
            mean = cloud.mean(axis=0)
            offsets = cloud-mean
            squared = np.sum(offsets**2, axis=1)
            shift, *_ = np.linalg.lstsq(2*offsets, squared-squared.mean(), rcond=1e-4)
            cx, cy, cz = mean+shift
            if cz < .1 or np.sqrt(squared.mean()+shift@shift) < .75:
                continue
            u, v = round(w/2+self.focal*cx/cz), round(h/2+self.focal*cy/cz)
            if 0 <= u < w and 0 <= v < h and self.depth[v, u] >= cz-.05:
                rims[name] = (u, v, float(cz))
        return rims

    def measurements(self):
        return "; ".join(f"{name} x={u:03},y={v:03}, depth {depth:.1f} m"
                         for name, (u, v, depth) in self.rims.items())
