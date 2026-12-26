"""Path providers return an ordered N x 3 array in world metres."""
from .astar import Planner, Ring, RINGS, MOVES


def astar(sim, rings):
    return Planner(sim.model).route(sim.data.qpos[:3], rings)


PLANNERS = {"astar": astar}


def plan(name, sim, rings):
    if name is None:
        return None
    return PLANNERS[name](sim, rings)
