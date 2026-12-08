"""Closed-loop arm control on the MuJoCo kitchen, for a learned policy.

`KitchenSim.execute` plays a whole hand-written motion. `ArmEnv` instead takes one small action
per step, so a policy has to get the arm to the right place itself and can fail:

    action = (dx, dy, dz, dwrist, grip), each in [-1, 1]
    dx, dy, dz   gripper translation, scaled by POS_STEP metres per step
    dwrist       wrist rotation about the y axis, scaled by WRIST_STEP radians per step
    grip         > 0 closes the gripper, <= 0 opens it

Contact is simplified, not simulated. Closing the gripper within a small tolerance of an object's
grasp point, a drawer handle or the stove knob attaches it; the attached thing then follows the
gripper (a drawer only along its rail, the knob only with the wrist). Opening the gripper drops a
held object onto whatever surface is below it. The plate cannot be grasped; a low gripper pushes
it. The gripper passes through everything else. So a rollout fails when the policy reaches for the
wrong thing, misses the grasp tolerance, or lets go in the wrong place, but not through slipping or
collisions.
"""

from __future__ import annotations

import math

import numpy as np

from .sim import CABINET_TOP, GRASP, HOME, ON_SIDE, REST, UPRIGHT, KitchenSim

ACTION_DIM = 5
PROPRIO_DIM = 5
POS_STEP = 0.04
WRIST_STEP = 0.25
WRIST_MAX = 1.6
LO = np.array([-0.55, -0.45, 0.0])
HI = np.array([0.55, 0.42, 0.85])

GRASPABLE = ("bowl", "wine bottle", "cream cheese")
GRASP_XY, GRASP_Z = 0.02, 0.03
DRAWER_Z = {"bottom": 0.062, "middle": 0.158, "top": 0.254}
HANDLE_Y, HANDLE_DZ = 0.165, 0.02  # where the gripper holds a closed drawer's handle
KNOB = (0.38, -0.14, 0.05)
PUSH_Z, PUSH_R = 0.05, 0.10  # the gripper pushes the plate when lower than PUSH_Z and closer than PUSH_R
BOTTLE_RADIUS = 0.031
IMAGE_SIZE = 224


def rot_y(v, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c])


def quat_y(angle: float) -> tuple[float, float, float, float]:
    return (math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0)


class ArmEnv(KitchenSim):
    def __init__(self, width: int = 480, height: int = 360):
        self.wrist, self.closed, self.attached, self.lying = 0.0, False, None, set()
        super().__init__(width, height)
        self.policy_renderer = self.mj.Renderer(self.model, height=240, width=320)

    # ----- state --------------------------------------------------------
    def reset(self, seed: int = 0, spread: float = 0.02) -> None:
        self.wrist, self.closed, self.attached, self.lying = 0.0, False, None, set()
        super().reset(seed, spread)
        self.data.mocap_quat[0] = UPRIGHT
        self.mj.mj_forward(self.model, self.data)

    def proprio(self) -> np.ndarray:
        g = (np.array(self.gripper) - LO) / (HI - LO) * 2 - 1
        return np.array([*g, self.wrist / WRIST_MAX * 2 - 1, 1.0 if self.closed else -1.0], dtype=np.float32)

    def target_after(self, action) -> np.ndarray:
        """Where `action` is meant to leave the gripper, in the units of `proprio()`."""
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        pos = (np.clip(np.array(self.gripper) + a[:3] * POS_STEP, LO, HI) - LO) / (HI - LO) * 2 - 1
        wrist = float(np.clip(self.wrist + a[3] * WRIST_STEP, 0.0, WRIST_MAX)) / WRIST_MAX * 2 - 1
        return np.array([*pos, wrist, 1.0 if a[4] > 0 else -1.0], dtype=np.float32)

    def action_toward(self, target) -> np.ndarray:
        """The action that moves the gripper toward a target given in the units of `proprio()`."""
        t = np.asarray(target, dtype=float)
        pos = (np.clip(t[:3], -1, 1) + 1) / 2 * (HI - LO) + LO
        wrist = (float(np.clip(t[3], -1, 1)) + 1) / 2 * WRIST_MAX
        d = (pos - np.array(self.gripper)) / POS_STEP
        return np.array([*np.clip(d, -1, 1), float(np.clip((wrist - self.wrist) / WRIST_STEP, -1, 1)),
                         1.0 if t[4] > 0 else -1.0])

    def policy_image(self) -> np.ndarray:
        """The front camera as the policy sees it: 224 x 224 RGB, uint8."""
        from PIL import Image

        self.mj.mj_forward(self.model, self.data)
        self.policy_renderer.update_scene(self.data, camera="front")
        img = Image.fromarray(self.policy_renderer.render()).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        return np.asarray(img)

    def handle(self, which: str) -> np.ndarray:
        return np.array([0.0, HANDLE_Y - self.joint(f"drawer_{which}"), DRAWER_Z[which] + HANDLE_DZ])

    # ----- one control step ---------------------------------------------
    def step(self, action) -> None:
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        g = np.array(self.gripper)
        target = np.clip(g + a[:3] * POS_STEP, LO, HI)
        wrist = float(np.clip(self.wrist + a[3] * WRIST_STEP, 0.0, WRIST_MAX))
        kind = self.attached[0] if self.attached else None

        if kind == "drawer":
            _, joint, y0, q0, anchor = self.attached
            q = float(np.clip(q0 + (y0 - target[1]), 0.0, 0.16))
            self.set_joint(joint, q)
            target = np.array([anchor[0], y0 - (q - q0), anchor[2]])
            wrist = self.wrist
        elif kind == "knob":
            _, w0, q0 = self.attached
            target = g
            self.set_joint("knob", float(np.clip(q0 + (wrist - w0), 0.0, WRIST_MAX)))
        self._glow()

        self.data.mocap_pos[0] = target
        self.data.mocap_quat[0] = quat_y(wrist)
        self.wrist = wrist
        if kind == "obj":
            _, name, offset = self.attached
            self.set_pose(name, target + rot_y(offset, wrist), quat_y(wrist))

        if target[2] < PUSH_Z and not (kind == "obj"):
            px, py, pz = self.pos("plate")
            d = np.array([px - target[0], py - target[1]])
            dist = float(np.linalg.norm(d))
            if dist < PUSH_R:
                d = d / dist if dist > 1e-6 else np.array([1.0, 0.0])
                p = np.clip(target[:2] + d * PUSH_R, LO[:2], HI[:2])
                self.set_pose("plate", (p[0], p[1], pz))

        want_closed = a[4] > 0
        if want_closed and not self.closed:
            self.closed = True
            self._try_attach()
        elif not want_closed and self.closed:
            self.closed = False
            self._release()
        self._set_fingers(open_=not self.closed)
        self.mj.mj_forward(self.model, self.data)

    def _glow(self) -> None:
        t = min(1.0, self.joint("knob") / 1.5)
        self.model.geom_rgba[self.burner] = (0.08 + 0.87 * t, 0.08 + 0.12 * t, 0.08 - 0.03 * t, 1)

    def _try_attach(self) -> None:
        g = np.array(self.gripper)
        for name in GRASPABLE:
            if name in self.lying:
                continue
            p = np.array(self.pos(name))
            d = g - (p + np.array([0.0, 0.0, GRASP[name]]))
            if math.hypot(d[0], d[1]) <= GRASP_XY and abs(d[2]) <= GRASP_Z:
                self.attached = ("obj", name, rot_y(p - g, -self.wrist))
                return
        for which in DRAWER_Z:
            d = g - self.handle(which)
            if abs(d[0]) <= 0.05 and abs(d[1]) <= GRASP_XY and abs(d[2]) <= 0.025:
                g = self.handle(which)  # the closing fingers centre on the handle
                self.data.mocap_pos[0] = g
                self.attached = ("drawer", f"drawer_{which}", float(g[1]), self.joint(f"drawer_{which}"), g.copy())
                return
        d = g - np.array(KNOB)
        if math.hypot(d[0], d[1]) <= GRASP_XY and abs(d[2]) <= GRASP_Z:
            self.data.mocap_pos[0] = KNOB
            self.attached = ("knob", self.wrist, self.joint("knob"))

    def _release(self) -> None:
        if self.attached and self.attached[0] == "obj":
            name = self.attached[1]
            x, y, z = self.pos(name)
            lying = self.wrist > 0.8
            rest = BOTTLE_RADIUS if (lying and name == "wine bottle") else REST[name]
            self.set_pose(name, (x, y, self._support(name, x, y, z - rest) + rest), ON_SIDE if lying else UPRIGHT)
            if lying:
                self.lying.add(name)
        self.attached = None

    def _support(self, name: str, x: float, y: float, bottom: float) -> float:
        """Height of the surface an object released at (x, y) with its underside at `bottom` lands on."""
        heights = [0.0 if abs(x) < 0.56 and abs(y) < 0.44 else -0.4]
        if abs(x - 0.38) < 0.12 and abs(y - 0.02) < 0.12:
            heights.append(0.045)  # stove
        if abs(x) < 0.19 and abs(y - 0.30) < 0.11:
            heights.append(CABINET_TOP)
        if abs(x + 0.40) < 0.11 and abs(y - 0.30) < 0.05:
            heights.append(0.024)  # rack
        for which, z in DRAWER_Z.items():
            q = self.joint(f"drawer_{which}")
            if q > 0.05 and abs(x) < 0.17 and abs(y - (0.30 - q)) < 0.095 and y < 0.19:
                heights.append(z - 0.032)  # floor of an open drawer, in front of the cabinet face
        for other, radius, top in (("plate", 0.09, 0.007), ("bowl", 0.06, 0.027)):
            if other != name:
                ox, oy, oz = self.pos(other)
                if math.hypot(x - ox, y - oy) < radius:
                    heights.append(oz + top)
        below = [h for h in heights if h <= bottom + 0.03]
        return max(below) if below else max(heights)

    def success(self, task_id: int) -> bool:
        """The goal holds and the arm has let go."""
        return self.attached is None and self.check(task_id)


__all__ = ["ArmEnv", "ACTION_DIM", "PROPRIO_DIM", "POS_STEP", "WRIST_STEP", "WRIST_MAX", "HOME", "IMAGE_SIZE"]
