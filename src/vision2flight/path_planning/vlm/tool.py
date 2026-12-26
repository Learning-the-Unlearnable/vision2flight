"""A bounded image-space waypoint tool. All pixels refer to one RGB-D capture."""
from dataclasses import dataclass
import re

import numpy as np


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    eye: np.ndarray
    rotation: np.ndarray
    origin: np.ndarray
    focal: float

    @classmethod
    def capture(cls, sim, rgbd):
        rgb, depth = rgbd
        camera = sim.data.cam("front")
        fov = sim.model.cam("front").fovy[0]
        return cls(rgb.copy(), depth.copy(), camera.xpos.copy(),
                   camera.xmat.reshape(3, 3).copy(), sim.data.qpos[:3].copy(),
                   .5*len(depth)/np.tan(np.deg2rad(fov)/2))

    @property
    def center(self):
        return np.array(self.depth.shape[::-1])/2

    def project(self, point):
        x, y, z = (point-self.eye) @ self.rotation
        if z >= -.01:
            return None
        return self.center + self.focal*np.array([x, -y]) / -z

    def ray(self, pixel):
        x, y = (np.asarray(pixel)-self.center)/self.focal
        return self.rotation @ [x, -y, -1.]

    def accepts(self, start, end):
        """Check the swept centerline and a hull margin against optical depth."""
        count = max(2, int(np.ceil(np.linalg.norm(end-start)/.06)))
        h, w = self.depth.shape
        for p in np.linspace(start, end, count+1):
            z = -((p-self.eye) @ self.rotation)[2]
            # The near field is outside the camera. The flight loop checks
            # this part independently with MuJoCo range measurements.
            if z < .18:
                continue
            x, y = np.floor(self.project(p)).astype(int)
            if not (0 <= x < w and 0 <= y < h):
                return False
            r = int(np.ceil(.14*self.focal/z))
            patch = self.depth[max(0, y-r):y+r+1, max(0, x-r):x+r+1]
            if not np.isfinite(patch).all() or patch.min() < z+.18:
                return False
        return True


def markers(frame, goal):
    """The virtual goal is absent from raw RGB. Project it into the image."""
    pixels = {}
    aim = frame.project(goal)
    width, height = frame.depth.shape[::-1]
    if aim is not None and np.all(aim >= 10) and np.all(aim < [width-10, height-10]):
        pixels["G"] = aim
    for label, (u, v) in zip("ABCDEFHIJ", ((u, v) for v in (.23, .5, .77)
                                           for u in (.16, .5, .84))):
        point = np.array([width*u, height*v])
        if "G" not in pixels or np.linalg.norm(point-pixels["G"]) >= 22:
            pixels[label] = point
    return pixels


def endpoint(frame, pixel, level):
    """1–10 gives 0.25–2.50 m along the ray, capped by depth and margin."""
    if type(level) is not int or not 1 <= level <= 10:
        raise ValueError("Distance level must be an integer from 1 to 10")
    u, v = pixel
    h, w = frame.depth.shape
    if not (0 <= u < w and 0 <= v < h):
        raise ValueError("Pixel outside image")
    ray = frame.ray(pixel)
    z = float(frame.depth[int(v), int(u)])
    if not np.isfinite(z) or z <= .45:
        raise ValueError("Invalid depth or insufficient clearance")
    return frame.eye + ray * min(.25*level/np.linalg.norm(ray), z-.28)


def set_waypoints(frame, waypoints):
    """Convert one to three (pixel x, pixel y, level) tuples into a safe prefix."""
    if not 1 <= len(waypoints) <= 3:
        raise ValueError("Expected one to three pixel waypoints")
    path = [frame.origin]
    for u, v, level in waypoints:
        try:
            point = endpoint(frame, (u, v), level)
        except ValueError:
            break
        if np.linalg.norm(point-path[-1]) < .12 or not frame.accepts(path[-1], point):
            break
        path.append(point)
    return np.array(path)


def decode(code, pixels):
    if not re.fullmatch(r"(?:[A-J][0-9]){1,3}", code):
        raise ValueError("Invalid set_waypoints arguments")
    if any(label not in pixels for label in code[::2]):
        raise ValueError("Unknown marker")
    return [(*pixels[label], int(digit) or 10) for label, digit in zip(code[::2], code[1::2])]
