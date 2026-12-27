"""Keyboard flight console."""
from concurrent.futures import ThreadPoolExecutor
import math
import argparse
from pathlib import Path

import numpy as np
import pygame as pg

from ..controller.flight import disturb, impulses, load_policy, Execution
from ..path_planning import PLANNERS
from ..path_planning.vlm.live import AsyncPlanner, LivePlanner, RingPlanner, default_task
from ..path_planning.vlm.server import Client, model_options
from ..controller.monitor import history, panel
from ..controller.runs import resolve_policy
from .courses import course, select_course, map_options
from .rings import COLORS


def draw_map(screen, sim, font, path, passed, ring_mode):
    center, scale = (12.5, 28) if len(sim.rings) == 5 else (5, 30)
    if not ring_mode:
        center, scale = 7, 48

    def point(x, y, *_):
        return round(512 + scale*(x-center)), round(578 - scale*y)

    if ring_mode:
        pg.draw.rect(screen, "#253748", (16, 338, 992, 480))
    else:
        pg.draw.rect(screen, "#253748", (*point(-2, 5), 864, 480))
        for x in range(-1, 16):
            pg.draw.line(screen, "#30465a", point(x, -5), point(x, 5))
        for y in range(-4, 5):
            pg.draw.line(screen, "#30465a", point(-2, y), point(16, y))
    for i in range(sim.model.ngeom):
        g = sim.model.geom(i)
        if g.name in ("floor", "ceiling", "hull"):
            continue
        if g.name == "block":
            x, y, z = sim.data.mocap_pos[0]
            if z < 0:
                continue
        else:
            x, y, z = g.pos
        a, b, h = g.size
        color = tuple(int(255*v) for v in g.rgba[:3])
        if g.name.startswith("pier"):
            pg.draw.circle(screen, color, point(x, y), round(a*48))
        else:
            width = 3 if z-h > 0 else 0
            pg.draw.rect(screen, color, (*point(x-a, y+b), 2*scale*a, 2*scale*b), width)
    if path is not None:
        pg.draw.lines(screen, "#a2e3fa", False, [point(*p) for p in path], 2)
        if ring_mode:
            for waypoint in path[1:]:
                pg.draw.circle(screen, "#a2e3fa", point(*waypoint), 4)
    for i, ring in enumerate(sim.rings):
        color = "#47eead" if i < passed else "#ffe460" if i == passed else "#ffffff"
        if ring_mode:
            color = list(COLORS.values())[i]
        x, y = point(*ring.center)
        dx, dy, _ = ring.normal
        pg.draw.circle(screen, "#152333", (x, y), 13)
        pg.draw.circle(screen, color, (x, y), 13, 2)
        if ring_mode:
            radius = ring.radius*scale
            pg.draw.line(screen, color, (x-radius*dy, y-radius*dx), (x+radius*dy, y+radius*dx), 3)
            screen.blit(font.render(f"{ring.center[2]:.1f}m", True, color), (x+15, y-10))
            continue
        pg.draw.line(screen, color, (x+dx*13, y-dy*13), (x+dx*23, y-dy*23), 3)
        screen.blit(font.render(str(i+1), True, color), (x-5, y-10))
    x, y, _ = sim.data.qpos[:3]
    arrow = [point(x+r*math.cos(sim.yaw+t), y+r*math.sin(sim.yaw+t))
             for r, t in ((.33, 0), (.24, 2.4), (.24, -2.4))]
    pg.draw.polygon(screen, "#ff5252" if sim.collision else "#ffffff", arrow)


def overlay(surface, sim, depth, passed):
    # Project virtual hoops onto the pilot display only. Hide occluded samples.
    cam = sim.data.cam("front")
    focal = 120 / np.tan(np.deg2rad(sim.model.cam("front").fovy[0])/2)
    theta = np.linspace(0, 2*np.pi, 256)
    for i, ring in enumerate(sim.rings[passed:], passed):
        dx, dy, _ = ring.normal
        rim = np.column_stack((-dy*np.cos(theta), dx*np.cos(theta), np.sin(theta)))
        points = (ring.center + ring.radius*rim - cam.xpos) @ cam.xmat.reshape(3, 3)
        z = -points[:, 2]
        uv = points[:, :2] * [focal, -focal] / np.maximum(z[:, None], .01) + [160, 120]
        visible = (z > .02) & (uv >= 0).all(axis=1) & (uv < [320, 240]).all(axis=1)
        for (u, v), d in zip(uv[visible].astype(int), z[visible]):
            if d <= depth[v, u] + .02:
                color = "#ffe460" if i == passed else "#8edfff"
                pg.draw.circle(surface, color, (int(u), int(v)), 3 if i == passed else 1)


def draw(screen, sim, font, rgbd, path, passed, auto):
    screen.fill("#101c29")

    def label(text, x, y, color="#eaf4ff"):
        screen.blit(font.render(text, True, color), (x, y))

    rgb, depth = rgbd
    ring_mode = isinstance(auto, RingPlanner)
    gray = np.uint8(255 * np.clip(1 - depth/(15 if ring_mode else 6), 0, 1))
    for x, frame in ((16, rgb), (352, np.repeat(gray[:, :, None], 3, axis=2))):
        surface = pg.surfarray.make_surface(frame.swapaxes(0, 1))
        if x == 16 and not sim.open_field:
            overlay(surface, sim, depth, passed)
        screen.blit(surface, (x, 43))
    label("01   FRONT  /  RGB", 16, 13)
    label("02   DEPTH  /  0-15 m" if ring_mode else "02   DEPTH  /  0-6 m near=white", 352, 13)
    label("03   RANGE  /  metres", 700, 13)
    for i, (name, value) in enumerate(sim.ranges().items()):
        distance = f"{value:5.2f}" if value >= 0 else "  inf"
        label(f"{name.upper():<6} {distance}", 700 + 149*(i%2), 50 + 30*(i//2),
              "#ffac69" if 0 <= value < .45 else "#72e7cf")
    x, y, z = sim.data.qpos[:3]
    label(f"XYZ   {x:5.2f} {y:5.2f} {z:5.2f} m", 700, 155)
    label(f"YAW   {math.degrees(sim.yaw):5.1f} deg", 700, 185)
    if sim.collision:
        label(f"CONTACT  {sim.collision}  /  R reset", 700, 235, "#ff8668")
    elif ring_mode:
        target = auto.order[passed] if auto.order and not auto.cleared else ""
        label("COMPLETE" if auto.finished else f"PASSED {passed}/{len(auto.order)}   {target.upper()}",
              700, 225, COLORS.get(target, "#72e7cf"))
    elif passed == len(sim.rings):
        label("ALL RINGS CLEARED", 700, 235, "#72e7cf")
    else:
        goal = sim.rings[passed]
        name = list(COLORS)[passed].upper() if sim.open_field else "RING"
        label(f"{name} {passed+1}/{len(sim.rings)}   Z {goal.center[2]:.1f} m", 700, 225,
              COLORS.get(name.lower(), "#ffe460"))
    label(f"SPEED {np.linalg.norm(sim.data.qvel[:3]):.2f} m/s", 700, 260)
    if not ring_mode and passed < len(sim.rings):
        label(f"dZ {sim.rings[passed].center[2]-z:+.2f} m", 867, 260)
    if isinstance(auto, AsyncPlanner):
        label(f"QWEN   {auto.status}     R restart    Esc quit", 16, 297)
    elif auto:
        status = "FOLLOW"
        if auto.holding:
            status = "WAIT / PLAN" if auto.stale else "HOLD / OBSTACLE"
        if auto.stream:
            status += f"   plan {auto.stream.count}"
        block = "" if sim.open_field else "B block path    "
        label(f"{status}     {block}R restart    Esc quit", 16, 297)
    else:
        label("W/S forward/back    A/D strafe    Space/Shift up/down    Q/E yaw    R reset    Esc quit", 16, 297)
    draw_map(screen, sim, font, path, passed, sim.open_field)



def options(argv=None):
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--controller", dest="policy", help="baseline, ppo or a checkpoint file")
    mode.add_argument("--watch", type=Path, help="Follow a training run")
    map_options(parser)
    parser.add_argument("--course", default="standard", help="standard, rings, random or a nonnegative seed")
    parser.add_argument("--planner", choices=[*PLANNERS, "vlm"], help="Path source for manual or automatic flight")
    parser.add_argument("--replan", action="store_true", help="Stream short plans with revisions and delays")
    parser.add_argument("--obstacle", action="store_true", help="Temporarily block the planned route")
    parser.add_argument("--gust", type=float, default=0., help="Max velocity impulse per axis in m/s")
    model_options(parser)
    parser.add_argument("--task", help="Natural-language VLM instruction")
    args = parser.parse_args(argv)
    select_course(parser, args)
    if args.map != "freight" and args.obstacle:
        parser.error("The temporary test block is only available on the freight map")
    if args.task is None:
        args.task = default_task(args.map)
    if args.planner == "vlm":
        if not args.policy or args.watch or args.replan or args.obstacle:
            parser.error("Use --planner vlm --controller ppo. VLM performs its own live replanning.")
        if args.backend == "local" and not (args.model_dir/"model.safetensors").is_file():
            parser.error("Run uv run --extra vlm vision2flight-vlm install first")
    if args.policy:
        try:
            args.policy = resolve_policy(args.policy)
        except ValueError as exc:
            parser.error(str(exc))
    if (args.policy or args.watch) and not args.planner:
        parser.error("Select --planner astar to use a controller")
    if (args.obstacle or args.replan) and not (args.policy or args.watch):
        parser.error("--obstacle and --replan require a controller and planner")
    if args.policy and not args.policy.is_file():
        parser.error(f"Missing controller checkpoint: {args.policy}")
    if args.watch and not (args.watch/"metrics.csv").is_file():
        parser.error("No validation yet. Wait for metrics.csv or load a checkpoint directly")
    if args.gust < 0:
        parser.error("--gust must be nonnegative")
    return args


def main():
    args = options()
    print(f"Map {args.map}, course: {args.course if args.course is not None else 'standard'}", flush=True)
    vlm = args.planner == "vlm"
    sim, rings, path = course(args.course, None if vlm else args.planner, args.map)
    sim.rings = rings
    sim.speed = args.speed
    ring_mode = vlm and sim.open_field
    gusts = impulses(args.course or 0, args.gust)
    rows = history(args.watch) if args.watch else []
    active = rows[-1]["update"] if rows else 0
    policy = args.watch/f"step-{active:.0f}.npz" if args.watch else args.policy
    if vlm:
        weights = load_policy(policy)
        if isinstance(weights, np.ndarray) or weights[0].shape[1] != 21:
            raise SystemExit("VLM needs a PPO checkpoint supporting short plans")
        planner = RingPlanner if ring_mode else LivePlanner
        model = Client(args.port) if args.backend == "server" else None
        flight = planner(weights, rings, args.task, args.model_dir, model=model, device=args.device)
    else:
        flight = Execution(path, load_policy(policy), rings, args.obstacle, args.replan, sim.speed) if policy else None
    passed = 0
    refresh = 0
    pg.display.init()
    pg.font.init()
    screen = pg.display.set_mode((1290 if args.watch else 1024, 850))
    pg.display.set_caption(f"vision2flight  /  {args.map}  /  {args.course if args.course is not None else 'standard'}"
                           f"  /  {args.planner or 'no path'}  /  {policy or 'manual'}")
    font = pg.font.SysFont("monospace", 17)
    clock = pg.time.Clock()
    elapsed = 0
    # OpenGL contexts are thread-local. Keep MuJoCo off the SDL display thread
    # so rendering a camera frame cannot replace Pygame's current context.
    renderer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera")
    try:
        while True:
            elapsed += min(clock.tick(30), 100)
            if args.watch and pg.time.get_ticks() >= refresh:
                rows = history(args.watch)
                refresh = pg.time.get_ticks()+500
            restart = args.watch and (sim.collision or flight.finished)
            selected = -1
            for event in pg.event.get():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    return
                if args.watch and event.type == pg.KEYDOWN and event.key in (pg.K_LEFT, pg.K_RIGHT):
                    current = next(i for i, row in enumerate(rows) if row["update"] == active)
                    selected = max(0, min(len(rows)-1, current + (1 if event.key == pg.K_RIGHT else -1)))
                    restart = True
                if event.type == pg.KEYDOWN and event.key == pg.K_b and flight and not vlm and not sim.open_field and not sim.collision:
                    flight.block_ahead()
                if event.type == pg.KEYDOWN and event.key == pg.K_r:
                    restart = True
            if restart:
                sim.reset()
                passed = 0
                if vlm:
                    flight.reset()
                elif flight:
                    if args.watch:
                        active = rows[selected]["update"]
                        policy = args.watch/f"step-{active:.0f}.npz"
                    flight = Execution(path, load_policy(policy), rings, args.obstacle, args.replan, sim.speed)
            keys = pg.key.get_pressed()
            while elapsed >= 20:
                if flight:
                    flight.step(sim, gusts)
                    passed = flight.passed
                else:
                    disturb(sim, round(sim.data.time/.02), gusts)
                    before = sim.data.qpos[:3].copy()
                    sim.step(sim.speed*(keys[pg.K_w]-keys[pg.K_s]), sim.speed*(keys[pg.K_a]-keys[pg.K_d]),
                             .75*sim.speed*(keys[pg.K_SPACE]-bool(pg.key.get_mods() & pg.KMOD_SHIFT)),
                             keys[pg.K_q]-keys[pg.K_e])
                    if passed < len(sim.rings) and sim.rings[passed].crossed(before, sim.data.qpos[:3]):
                        passed += 1
                elapsed -= 20
            rgbd = renderer.submit(sim.rgbd).result()
            if vlm:
                flight.observe(sim, rgbd)
                path = flight.path
            visible_path = flight.ref[:, :3] if args.replan else path
            draw(screen, sim, font, rgbd, visible_path, passed, flight)
            if args.watch:
                panel(screen, font, rows, active)
            pg.display.flip()
    finally:
        try:
            renderer.submit(sim.close).result()
        finally:
            renderer.shutdown()
            if vlm:
                flight.close()
            pg.quit()


if __name__ == "__main__":
    main()
