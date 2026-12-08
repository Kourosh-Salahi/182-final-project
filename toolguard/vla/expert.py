"""A state-reading expert for `ArmEnv`, used only to produce demonstrations.

It follows the same pick / place / pull / turn / push motions as the scripted arm in `sim.py`,
but as a closed-loop controller that emits one `ArmEnv` action per step. It reads object positions
from the simulator, which the learned policy never sees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..armenv import DRAWER_Z, HANDLE_DZ, HANDLE_Y, KNOB, POS_STEP, PUSH_R, WRIST_STEP, ArmEnv
from ..sim import CABINET_TOP, GRASP, HOME, REST

PLATE_GOAL = np.array([0.38, -0.20])
NOISE_FREE_RADIUS = 0.06  # no exploration noise this close to a waypoint


@dataclass
class Waypoint:
    pos: tuple | Callable[[ArmEnv], np.ndarray]
    wrist: float = 0.0
    closed: bool = False
    done: Callable[[ArmEnv], bool] | None = None  # overrides "position reached"


def _pick_place(env: ArmEnv, obj: str, dest, lying: bool = False) -> list[Waypoint]:
    x, y, z = env.pos(obj)
    gz = GRASP[obj]
    grasp = (x, y, z + gz)
    if lying:  # the bottle is tilted about its neck, so its body ends up beside the gripper
        w, place, lift = math.pi / 2, (dest[0] + gz, dest[1], dest[2]), 0.32
    else:
        w, place, lift = 0.0, (dest[0], dest[1], dest[2] + gz), max(z, dest[2]) + gz + 0.2
    return [
        Waypoint((x, y, z + gz + 0.15)),
        Waypoint(grasp),
        Waypoint(grasp, closed=True),
        Waypoint((x, y, lift), closed=True),
        Waypoint((place[0], place[1], lift), wrist=w, closed=True),
        Waypoint(place, wrist=w, closed=True),
        Waypoint(place, wrist=w),
        Waypoint((place[0], place[1], place[2] + 0.15)),
    ]


def _open_drawer(which: str) -> list[Waypoint]:
    z = DRAWER_Z[which] + HANDLE_DZ
    return [
        Waypoint((0.0, HANDLE_Y - 0.10, z)),
        Waypoint((0.0, HANDLE_Y, z)),
        Waypoint((0.0, HANDLE_Y, z), closed=True),
        Waypoint((0.0, HANDLE_Y - 0.15, z), closed=True),
        Waypoint((0.0, HANDLE_Y - 0.15, z)),
        Waypoint((0.0, HANDLE_Y - 0.22, z + 0.10)),
    ]


def _push_plate(env: ArmEnv) -> list[Waypoint]:
    def plate(e):
        return np.array(e.pos("plate")[:2])

    def behind(e, gap):
        d = PLATE_GOAL - plate(e)
        return plate(e) - d / max(np.linalg.norm(d), 1e-6) * (PUSH_R + gap)

    start = behind(env, 0.03)

    def push(e):
        d = PLATE_GOAL - plate(e)
        dist = float(np.linalg.norm(d))
        xy = behind(e, 0.0) + d / max(dist, 1e-6) * min(dist, 0.9 * POS_STEP)
        return np.array([xy[0], xy[1], 0.03])

    return [
        Waypoint((start[0], start[1], 0.20)),
        Waypoint((start[0], start[1], 0.03)),
        Waypoint(push, done=lambda e: np.linalg.norm(PLATE_GOAL - plate(e)) < 0.01),
        Waypoint(lambda e: np.array([e.gripper[0], e.gripper[1], 0.20]), done=lambda e: e.gripper[2] > 0.19),
    ]


def plan(env: ArmEnv, task_id: int) -> list[Waypoint]:
    """Waypoints for one LIBERO-Goal task, from the current state of the scene."""
    if task_id == 0:
        wps = _open_drawer("middle")
    elif task_id == 1:
        wps = _pick_place(env, "bowl", (0.38, 0.035, 0.045 + REST["bowl"]))
    elif task_id == 2:
        wps = _pick_place(env, "wine bottle", (0.09, 0.30, CABINET_TOP + REST["wine bottle"]))
    elif task_id == 3:
        wps = _open_drawer("top") + _pick_place(env, "bowl", (0.0, 0.15, DRAWER_Z["top"] - 0.032 + REST["bowl"]))
    elif task_id == 4:
        wps = _pick_place(env, "bowl", (-0.07, 0.30, CABINET_TOP + REST["bowl"]))
    elif task_id == 5:
        wps = _push_plate(env)
    elif task_id == 6:
        bx, by, bz = env.pos("bowl")
        wps = _pick_place(env, "cream cheese", (bx, by, bz + 0.027 + REST["cream cheese"]))
    elif task_id == 7:
        wps = [
            Waypoint((KNOB[0], KNOB[1] - 0.06, 0.12)),
            Waypoint(KNOB),
            Waypoint(KNOB, closed=True),
            Waypoint(KNOB, wrist=1.5, closed=True),
            Waypoint(KNOB, wrist=1.5),
            Waypoint((KNOB[0], KNOB[1] - 0.06, 0.16)),
        ]
    elif task_id == 8:
        px, py, pz = env.pos("plate")
        wps = _pick_place(env, "bowl", (px, py, pz + 0.007 + REST["bowl"]))
    elif task_id == 9:
        wps = _pick_place(env, "wine bottle", (-0.40, 0.30, 0.024 + 0.031), lying=True)
    else:
        raise ValueError(f"unknown task id {task_id}")
    return wps + [Waypoint(HOME)]


class Expert:
    def __init__(self, env: ArmEnv, task_id: int):
        self.env, self.plan, self.i = env, plan(env, task_id), 0

    @property
    def done(self) -> bool:
        return self.i >= len(self.plan)

    def _error(self, wp: Waypoint):
        pos = wp.pos(self.env) if callable(wp.pos) else np.array(wp.pos)
        return pos - np.array(self.env.gripper), wp.wrist - self.env.wrist

    def act(self) -> np.ndarray:
        """The action for the current state. Zero motion with an open gripper once the plan is finished."""
        env = self.env
        while not self.done:
            wp = self.plan[self.i]
            dpos, dw = self._error(wp)
            if wp.done is not None:
                reached = wp.done(env)
            else:
                reached = np.linalg.norm(dpos) < 0.004 and abs(dw) < 0.01 and env.closed == wp.closed
            if not reached:
                grip = 1.0 if wp.closed else -1.0
                return np.array([*np.clip(dpos / POS_STEP, -1, 1), float(np.clip(dw / WRIST_STEP, -1, 1)), grip])
            self.i += 1
        return np.array([0.0, 0.0, 0.0, 0.0, -1.0])

    def noise_scale(self) -> float:
        """How much exploration noise the current phase tolerates: full when travelling, a third
        close to a waypoint, none while pushing the plate or holding a handle or the knob."""
        if self.done:
            return 0.0
        wp = self.plan[self.i]
        if wp.done is not None or self.env.attached is not None and self.env.attached[0] != "obj":
            return 0.0
        if float(np.linalg.norm(self._error(wp)[0])) > NOISE_FREE_RADIUS:
            return 1.0
        return 1 / 3 if self.env.attached is None else 0.0


def run_expert(env: ArmEnv, task_id: int, max_steps: int = 400, noise: float = 0.0, rng=None, record=None,
               slips: float = 0.0) -> bool:
    """Run the expert to the end of its plan. With `noise`, the executed action is perturbed while
    the recorded one stays clean (as in DART), so the data shows how to recover from small errors.
    With `slips`, the gripper is also closed by mistake now and then (with that probability per
    step, while it is empty and should be open), so the data shows what to do with a gripper that
    has closed on nothing: open it and carry on.

    `record(env, action)` is called before each step with the clean action.
    """
    expert = Expert(env, task_id)
    for _ in range(max_steps):
        action = expert.act()
        if expert.done:
            break
        if record:
            record(env, action)
        executed = action.copy()
        if noise and rng is not None:
            scale = expert.noise_scale()
            if scale == 1.0 or (scale and rng.random() < 0.3):
                executed[:3] += rng.normal(0, noise * scale, 3)
        if slips and rng is not None and env.attached is None and action[4] <= 0 and rng.random() < slips:
            executed[4] = 1.0
        env.step(executed)
    return expert.done and env.success(task_id)
