"""One step is 20 ms. World axes at spawn and body axes are forward, left, up."""
import os
from pathlib import Path
import sys

# GLFW's Wayland context can conflict with the SDL window used by the console.
# Render camera images through EGL instead; MuJoCo reads this on first import.
if sys.platform == "linux" and os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np

RAYS = dict(front=(1, 0, 0), left=(0, 1, 0), right=(0, -1, 0),
            rear=(-1, 0, 0), up=(0, 0, 1), down=(0, 0, -1))


class Simulation:
    def __init__(self, xml=None):
        self.model = (mj.MjModel.from_xml_string(xml) if xml else
                      mj.MjModel.from_xml_path(str(Path(__file__).with_name("course.xml"))))
        self.data = mj.MjData(self.model)
        self.body = self.model.body("drone").id
        self.open_field = False
        self.speed = .85
        self.renderer = None
        self.reset()
        # The A* map is available before flight. Keep a frozen scan reference
        # without the dynamic test block. The vehicle itself is excluded.
        self.map_data = mj.MjData(self.model)
        mj.mj_forward(self.model, self.map_data)

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        self.collision = None
        self.hold = self.data.qpos[:3].copy()
        self.command = np.zeros(3)
        self.turn = 0.

    @property
    def rotation(self):
        return self.data.xmat[self.body].reshape(3, 3)

    @property
    def yaw(self):
        return np.arctan2(self.rotation[1, 0], self.rotation[0, 0])

    def step(self, forward=0., left=0., up=0., yaw_rate=0.):
        """Heading-relative m/s and rad/s. Latch first contact until reset."""
        if self.collision is not None:
            return self.collision
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        limit = max(1., self.speed + .15)
        velocity = np.clip([c*forward - s*left, s*forward + c*left, up], -limit, limit)
        yaw_rate = np.clip(yaw_rate, -1.5, 1.5)
        if self.open_field:
            # Keep world velocity continuous across yaw changes, replans and
            # controller handovers. Limit the vector, including diagonal motion.
            dt = 4*self.model.opt.timestep
            velocity *= min(1., self.speed/max(np.linalg.norm(velocity), 1e-8))
            delta = velocity-self.command
            self.command += delta*min(dt/.16, 1.55*dt/max(np.linalg.norm(delta), 1e-8))
            self.turn += np.clip((yaw_rate-self.turn)*dt/.15, -2.6*dt, 2.6*dt)
            velocity, yaw_rate = self.command, self.turn
        for _ in range(4):
            self._stabilize(velocity, yaw_rate)
            mj.mj_step(self.model, self.data)
            mj.mj_forward(self.model, self.data)
            for contact in self.data.contact:
                if contact.dist <= 0:
                    for geom in contact.geom:
                        if self.model.geom_bodyid[geom] != self.body:
                            self.collision = self.model.geom(geom).name
                            return self.collision
        return None

    def _stabilize(self, velocity, yaw_rate):
        # Track a moving position target. Limit accumulated error after disturbances.
        d, rot = self.data, self.rotation
        self.hold += velocity * self.model.opt.timestep
        error = np.clip(self.hold - d.qpos[:3], -.25, .25)
        self.hold[:] = d.qpos[:3] + error
        # Increase velocity damping at a stationary setpoint for gust recovery.
        damping = 5. if velocity.any() else 8.
        accel = np.clip(12 * error + damping * (velocity - d.qvel[:3]), -4, 4)
        if self.open_field:
            horizontal = np.linalg.norm(accel[:2])
            accel[:2] *= min(1., 1.9/max(horizontal, 1e-8))
        accel[2] += 9.81
        # Align body Z with requested acceleration using body-frame torques.
        direction = rot.T @ accel / np.linalg.norm(accel)
        alpha = 400 * np.array([-direction[1], direction[0], 0.])
        alpha += 35 * (np.array([0., 0., yaw_rate]) - d.qvel[3:])
        d.xfrc_applied[self.body, :3] = (
            rot[:, 2] * self.model.body_mass[self.body] * max(0., rot[:, 2] @ accel)
        )
        d.xfrc_applied[self.body, 3:] = rot @ (self.model.body_inertia[self.body] * alpha)

    def set_block(self, point=None):
        """Move the physical test obstacle, or park it below the floor."""
        self.data.mocap_pos[0] = point if point is not None else (0, 0, -3)
        mj.mj_forward(self.model, self.data)

    def range_to(self, point, *, changes_only=False):
        """Steer a range beam toward a preview point, ignoring hits beyond it."""
        delta = point - self.data.qpos[:3]
        length = np.linalg.norm(delta)
        if length < 1e-6:
            return np.inf
        beam = (self.data.qpos[:3], delta/length, None, True, self.body, None)
        hit = mj.mj_ray(self.model, self.data, *beam)
        if not 0 <= hit <= length:
            return np.inf
        if changes_only:
            expected = mj.mj_ray(self.model, self.map_data, *beam)
            if expected >= 0 and expected <= hit + .01:
                return np.inf
        return hit

    def ranges(self):
        """Single rays from body center in metres, excluding decorative geometry."""
        groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        return {key: mj.mj_ray(self.model, self.data, self.data.qpos[:3],
                               self.rotation @ axis, groups, True, self.body, None)
                for key, axis in RAYS.items()}

    def observe(self):
        """Snapshot at the current physics time, without advancing the simulation."""
        rgb, depth = self.rgbd()
        return dict(time=self.data.time, position=self.data.qpos[:3].copy(),
                    quaternion_wxyz=self.data.qpos[3:].copy(),
                    world_velocity=self.data.qvel[:3].copy(),
                    body_rates=self.data.qvel[3:].copy(), ranges=self.ranges(),
                    rgb=rgb, depth=depth, collision=self.collision)

    def rgbd(self):
        if self.renderer is None:
            self.renderer = mj.Renderer(self.model, height=240, width=320)
        r = self.renderer
        r.update_scene(self.data, camera="front")
        r.disable_depth_rendering()
        rgb = r.render()
        r.enable_depth_rendering()
        depth = r.render()
        if self.open_field:
            from .rings import render_hoops
            render_hoops(self, rgb, depth)
        return rgb, depth

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
