"""Keyboard flight console."""
from concurrent.futures import ThreadPoolExecutor
import math
import argparse
import secrets
from pathlib import Path

import numpy as np
import pygame as pg

from ..controller.flight import disturb, impulses, load_policy, Execution
from ..path_planning import PLANNERS
from ..path_planning.vlm.live import LivePlanner, TASK
from ..path_planning.vlm.model import DEFAULT
from ..controller.monitor import history, panel
from ..controller.runs import resolve_policy
from .courses import course


def draw_map(screen, sim, font, path, passed):
    def point(x, y, *_):
        return round(512 + 48*(x-7)), round(578 - 48*y)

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
            pg.draw.rect(screen, color, (*point(x-a, y+b), 96*a, 96*b), width)
    if path is not None:
        pg.draw.lines(screen, "#a2e3fa", False, [point(*p) for p in path], 2)
    for i, ring in enumerate(sim.rings):
        color = "#47eead" if i < passed else "#ffe460" if i == passed else "#ffffff"
        x, y = point(*ring.center)
        dx, dy, _ = ring.normal
        pg.draw.circle(screen, "#152333", (x, y), 13)
        pg.draw.circle(screen, color, (x, y), 13, 2)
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
                pg.draw.circle(surface, "#ffe460" if i == passed else "#8edfff",
                               (int(u), int(v)), 3 if i == passed else 1)


def draw(screen, sim, font, rgbd, path, passed, auto):
    screen.fill("#101c29")

    def label(text, x, y, color="#eaf4ff"):
        screen.blit(font.render(text, True, color), (x, y))

    rgb, depth = rgbd
    gray = np.uint8(255 * np.clip(1 - depth/6, 0, 1))
    for x, frame in ((16, rgb), (352, np.repeat(gray[:, :, None], 3, axis=2))):
        surface = pg.surfarray.make_surface(frame.swapaxes(0, 1))
        if x == 16:
            overlay(surface, sim, depth, passed)
        screen.blit(surface, (x, 43))
    label("01   FRONT  /  RGB", 16, 13)
    label("02   DEPTH  /  0-6 m near=white", 352, 13)
    label("03   RANGE  /  metres", 700, 13)
    for i, (name, value) in enumerate(sim.ranges().items()):
        label(f"{name.upper():<6} {value:5.2f}", 700 + 149*(i%2), 50 + 30*(i//2),
              "#ffac69" if value < .45 else "#72e7cf")
    x, y, z = sim.data.qpos[:3]
    label(f"XYZ   {x:5.2f} {y:5.2f} {z:5.2f} m", 700, 155)
    label(f"YAW   {math.degrees(sim.yaw):5.1f} deg", 700, 185)
    if sim.collision:
        label(f"CONTACT  {sim.collision}  /  R reset", 700, 235, "#ff8668")
    elif passed == len(sim.rings):
        label("ALL RINGS CLEARED", 700, 235, "#72e7cf")
    else:
        goal = sim.rings[passed]
        label(f"RING {passed+1}/{len(sim.rings)}   Z {goal.center[2]:.1f} m", 700, 225, "#ffe460")
        label(f"DELTA Z {goal.center[2]-z:+.2f} m", 700, 252)
    if isinstance(auto, LivePlanner):
        label(f"QWEN   {auto.status}     R restart    Esc quit", 16, 297)
    elif auto:
        status = "FOLLOW"
        if auto.holding:
            status = "WAIT / PLAN" if auto.stale else "HOLD / OBSTACLE"
        if auto.stream:
            status += f"   plan {auto.stream.count}"
        label(f"{status}     B block path    R restart    Esc quit", 16, 297)
    else:
        label("W/S forward/back    A/D strafe    Space/Shift up/down    Q/E yaw    R reset    Esc quit", 16, 297)
    draw_map(screen, sim, font, path, passed)



def options(argv=None):
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--controller", dest="policy", help="baseline, ppo or a checkpoint file")
    mode.add_argument("--watch", type=Path, help="Follow a training run")
    parser.add_argument("--course", default="standard", help="standard, random or a nonnegative seed")
    parser.add_argument("--planner", choices=[*PLANNERS, "vlm"], help="Path source for manual or automatic flight")
    parser.add_argument("--replan", action="store_true", help="Stream short plans with revisions and delays")
    parser.add_argument("--obstacle", action="store_true", help="Temporarily block the planned route")
    parser.add_argument("--gust", type=float, default=0., help="Max velocity impulse per axis in m/s")
    parser.add_argument("--task", default=TASK, help="Natural-language VLM instruction")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT)
    args = parser.parse_args(argv)
    if args.planner == "vlm":
        if not args.policy or args.watch or args.replan or args.obstacle:
            parser.error("Use --planner vlm --controller ppo. VLM performs its own live replanning.")
        if not (args.model_dir/"model.safetensors").is_file():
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
    if args.course == "random":
        args.course = secrets.randbelow(2**31)
    elif args.course == "standard":
        args.course = None
    elif args.course.isdecimal():
        args.course = int(args.course)
    else:
        parser.error("Choose --course standard, random or a nonnegative seed")
    if args.gust < 0:
        parser.error("--gust must be nonnegative")
    return args


def main():
    args = options()
    print(f"Course: {args.course if args.course is not None else 'standard'}", flush=True)
    vlm = args.planner == "vlm"
    sim, rings, path = course(args.course, None if vlm else args.planner)
    sim.rings = rings
    gusts = impulses(args.course or 0, args.gust)
    rows = history(args.watch) if args.watch else []
    active = rows[-1]["update"] if rows else 0
    policy = args.watch/f"step-{active:.0f}.npz" if args.watch else args.policy
    if vlm:
        weights = load_policy(policy)
        if isinstance(weights, np.ndarray) or weights[0].shape[1] != 21:
            raise SystemExit("VLM needs a PPO checkpoint supporting short plans")
        flight = LivePlanner(weights, rings, args.task, args.model_dir)
    else:
        flight = Execution(path, load_policy(policy), rings, args.obstacle, args.replan) if policy else None
    passed = 0
    refresh = 0
    pg.display.init()
    pg.font.init()
    screen = pg.display.set_mode((1290 if args.watch else 1024, 850))
    pg.display.set_caption(f"vision2flight  /  {args.course if args.course is not None else 'standard'}"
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
                if event.type == pg.KEYDOWN and event.key == pg.K_b and flight and not vlm and not sim.collision:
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
                    flight = Execution(path, load_policy(policy), rings, args.obstacle, args.replan)
            keys = pg.key.get_pressed()
            while elapsed >= 20:
                if flight:
                    flight.step(sim, gusts)
                    passed = flight.passed
                else:
                    disturb(sim, round(sim.data.time/.02), gusts)
                    before = sim.data.qpos[:3].copy()
                    sim.step(.8*(keys[pg.K_w]-keys[pg.K_s]), .8*(keys[pg.K_a]-keys[pg.K_d]),
                             .6*(keys[pg.K_SPACE]-bool(pg.key.get_mods() & pg.KMOD_SHIFT)),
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
