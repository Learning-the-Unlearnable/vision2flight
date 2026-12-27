"""Reproducible random freight yards, compiled before physics initialization."""
import secrets
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .core import Simulation
from ..path_planning import Planner, Ring, RINGS, MOVES, plan


def random_xml(rng):
    root = ET.parse(Path(__file__).with_name("course.xml"))
    world = root.find("worldbody")
    occupied = [(np.array([0., 0.]), np.array([.8, .8]))]
    for g in list(world.findall("geom")):
        name = g.get("name")
        if name in ("floor", "ceiling", "left", "right", "start", "end"):
            continue
        if name.startswith("pier"):
            half = np.repeat(rng.uniform(.28, .55), 2)
            height = 2.5
            size = [half[0], height]
        elif name.startswith("cargo"):
            half = rng.permutation([rng.uniform(.5, .85), rng.uniform(1., 1.8)])
            height = rng.uniform(.45, 1.9)
            size = [*half, height]
        else:
            world.remove(g)
            continue
        for _ in range(100):
            xy = rng.uniform([-2, -5]+half, [16, 5]-half)
            if all(np.any(abs(xy-p) > half+extent+.16) for p, extent in occupied):
                occupied.append((xy, half))
                g.set("pos", " ".join(map(str, [*xy, height])))
                g.set("size", " ".join(map(str, size)))
                break
        else:
            world.remove(g)
    return ET.tostring(root.getroot(), encoding="unicode")


def map_options(parser):
    parser.add_argument("--map", choices=["freight", "rings", "slalom"], default="freight")
    parser.add_argument("--speed", type=float, help="Cruise speed in m/s (0.3 to 3)")


def select_course(parser, args):
    if args.course == "rings":
        args.map = "rings"
        args.course = "standard"
    if args.speed is None:
        args.speed = .85 if args.map == "freight" else 1.7
    if not .3 <= args.speed <= 3:
        parser.error("--speed must be between 0.3 and 3 m/s")
    if args.course == "random":
        args.course = secrets.randbelow(2**31)
    elif args.course == "standard":
        args.course = None
    elif args.course.isdecimal():
        args.course = int(args.course)
    else:
        parser.error("Choose --course standard, random or a nonnegative seed")


def course(seed=None, provider="astar", map_name="freight"):
    if seed == "rings" or map_name in ("rings", "slalom"):
        from .rings import open_field
        return open_field(None if seed == "rings" else seed, provider, map_name == "slalom")
    if seed is None:
        sim = Simulation()
        return sim, RINGS, plan(provider, sim, RINGS)
    rng = np.random.default_rng(seed)
    for _ in range(20):
        sim = Simulation(random_xml(rng))
        planner = Planner(sim.model)
        rings = []
        start = np.array([0., 0., 1.])
        for template in RINGS:
            normal = np.array(template.normal)
            for _ in range(100):
                center = np.round((np.array(template.center) + rng.uniform(-2, 2, 3))*2)/2
                center = np.clip(center, [1.5, -4, 1], [15, 4, 4])
                if np.linalg.norm(center-start) < 2 or (center-start) @ normal < .5:
                    continue
                if any(np.linalg.norm(center-r.center) < 1.8 for r in rings):
                    continue
                # Reserve the approach, exit and room around the entire hoop.
                if (planner.clear(center-.5*normal, normal[None]).all()
                        and planner.clear(center, MOVES*1.3).all()):
                    rings.append(Ring(tuple(center), template.normal))
                    start = center
                    break
            else:
                break
        if len(rings) == len(RINGS):
            try:
                return sim, tuple(rings), plan(provider, sim, rings)
            except ValueError:
                continue
    raise RuntimeError(f"No feasible course for seed {seed}")
