"""Bidirectional hoops rendered in the body-mounted RGB-D camera."""
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .core import Simulation
from ..path_planning import Ring, plan

COLORS = {"red": (255, 40, 40), "blue": (35, 100, 255), "green": (25, 235, 90),
          "yellow": (255, 222, 15), "purple": (190, 50, 255)}


class Hoop(Ring):
    def crossed(self, start, end):
        return super().crossed(start, end) or super().crossed(end, start)


HOOPS = (
    Hoop((4., 5., 2.), (1., 0., 0.), 1.15),
    Hoop((9., 0., 3.), (1., 0., 0.), 1.15),
    Hoop((6.5, -5., 1.5), (-1., 0., 0.), 1.15),
)


def layout(seed):
    if seed is None:
        return HOOPS
    rng = np.random.default_rng(seed)
    # Separate the three approaches in bearing and depth.
    centers = [(rng.integers(7, 10)/2, rng.integers(9, 13)/2),
               (rng.integers(19, 23)/2, rng.integers(-2, 3)/2),
               (rng.integers(13, 15)/2, -rng.integers(9, 13)/2)]
    rng.shuffle(centers)
    return tuple(Hoop((x, y, rng.integers(3, 9)/2), ring.normal, ring.radius)
                 for (x, y), ring in zip(centers, HOOPS))


def slalom_layout(seed):
    rng = np.random.default_rng(seed)
    centers = [(5, 1, 2), (10, -2, 4.5), (15, 2, 2), (20, -2, 5), (25, 1, 2)]
    if seed is not None:
        side = rng.choice([-1, 1])
        centers = [(x, side*y+rng.integers(-1, 2)*.5, z+rng.integers(-1, 2)*.5)
                   for x, y, z in centers]
    return tuple(Hoop(center, (1., 0., 0.), .95) for center in centers)


def open_field(seed=None, provider=None, slalom=False):
    world = ET.parse(Path(__file__).with_name("course.xml")).getroot()
    bodies = world.find("worldbody")
    for geom in list(bodies.findall("geom")):
        if geom.get("name") == "floor":
            geom.attrib.update(type="plane", pos="0 0 0", size="0 0 .1")
        else:
            bodies.remove(geom)
    bodies.remove(bodies.find("body[@name='blocker']"))
    rings = slalom_layout(seed) if slalom else layout(seed)
    if slalom:
        # Alternate tall side pylons with low barriers under the high gates.
        for i, ring in enumerate(rings):
            x, y, z = ring.center
            side = -1 if y > 0 else 1
            ET.SubElement(bodies, "geom", name=f"pylon{i}", pos=f"{x} {y+side*2.7} 3",
                          size=".45 .65 3", rgba=".88 .36 .15 1")
            if i % 2:
                height = (z-1.6)/2
                ET.SubElement(bodies, "geom", name=f"barrier{i}", pos=f"{x} {y} {height}",
                              size=f".35 1.8 {height}", rgba=".12 .48 .6 1")
    sim = Simulation(ET.tostring(world, encoding="unicode"))
    sim.rings = rings
    sim.open_field = True
    return sim, rings, plan(provider, sim, rings)


def render_hoops(sim, rgb, depth):
    """Intersect the actual camera rays with the hoop planes in optical depth."""
    camera = sim.data.cam("front")
    rotation = camera.xmat.reshape(3, 3)
    h, w = depth.shape
    focal = .5*h / np.tan(np.deg2rad(sim.model.cam("front").fovy[0])/2)
    v, u = np.ogrid[:h, :w]
    right = (u.astype(np.float32)-w/2)/focal
    up = (h/2-v.astype(np.float32))/focal
    for ring, color in zip(sim.rings, COLORS.values()):
        center = (ring.center-camera.xpos) @ rotation
        if center[2] > ring.radius+.18:
            continue
        normal = ring.normal @ rotation
        den = right*normal[0] + up*normal[1] - normal[2]
        t = np.full_like(depth, -1.)
        np.divide(center @ normal, den, out=t, where=abs(den) > 1e-6)
        radius2 = (t*right-center[0])**2 + (t*up-center[1])**2 + (t+center[2])**2
        hit = ((t > .02) & (t < depth) & (radius2 >= ring.radius**2)
               & (radius2 <= (ring.radius+.18)**2))
        rgb[hit] = color
        depth[hit] = t[hit]
