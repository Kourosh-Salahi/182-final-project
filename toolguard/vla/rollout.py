"""Running MiniVLA in `ArmEnv`, and measuring how often it reaches the goal it was asked for."""

from __future__ import annotations

import numpy as np

from ..armenv import ArmEnv
from ..experiments import wilson
from ..tasks import LIBERO_GOAL_TASKS
from .lang import HELD_OUT

MAX_STEPS = 220  # the longest demonstration (open the top drawer, then put the bowl inside) is about 130


def rollout(model, env: ArmEnv, instruction: str, max_steps: int = MAX_STEPS, replan: int = 4,
            frames: list | None = None) -> int:
    """Let the policy act on `instruction` until it stops moving or `max_steps` pass. Returns steps taken.

    The policy predicts gripper targets for the next few steps and the first `replan` of them are
    followed before it looks again. It is never told whether it succeeded: the rollout ends when
    two predictions in a row ask for no motion with the gripper open.
    """
    idle = 0
    for t in range(0, max_steps, replan):
        targets = model.act(env.policy_image(), instruction, env.proprio())[:replan]
        still = True
        for target in targets:
            a = env.action_toward(target)
            still = still and np.abs(a[:4]).max() < 0.15 and a[4] <= 0
            env.step(a)
            if frames is not None:
                frames.append(env.render())
        idle = idle + 1 if still else 0
        if idle >= 2:
            return t + replan
    return max_steps


def evaluate(model, phrases: dict[int, tuple[str, ...]] | None = None, episodes: int = 10, spread: float = 0.02,
             env: ArmEnv | None = None, log=None) -> dict:
    """Success rate per task. Episode k of every task uses scene seed k, as the harness does.

    `phrases` maps a task id to the wordings to try (default: the LIBERO-Goal instruction).
    Besides success on the requested goal, counts rollouts that ended in a *different* goal's
    success state, which is what a misread instruction would look like.
    """
    env = env or ArmEnv()
    rows = []
    for task in LIBERO_GOAL_TASKS:
        wordings = phrases[task.id] if phrases else (task.instruction,)
        ok = wrong = n = steps = 0
        for phrase in wordings:
            for k in range(episodes):
                env.reset(seed=k, spread=spread)
                before = {t.id for t in LIBERO_GOAL_TASKS if env.success(t.id)}
                steps += rollout(model, env, phrase)
                good = env.success(task.id)
                ok += good
                wrong += (not good) and any(
                    env.success(t.id) for t in LIBERO_GOAL_TASKS if t.id != task.id and t.id not in before
                )
                n += 1
        lo, hi = wilson(ok, n)
        rows.append({"task_id": task.id, "task": task.instruction, "k": ok, "n": n, "rate": ok / n,
                     "ci95": [lo, hi], "other_goal": wrong, "mean_steps": steps / n})
        if log:
            log(f"  task {task.id}: {ok}/{n}  ({task.instruction})")
    k, n = sum(r["k"] for r in rows), sum(r["n"] for r in rows)
    lo, hi = wilson(k, n)
    return {"spread": spread, "episodes": episodes, "k": k, "n": n, "rate": k / n, "ci95": [lo, hi],
            "other_goal": sum(r["other_goal"] for r in rows), "tasks": rows}


__all__ = ["rollout", "evaluate", "HELD_OUT", "MAX_STEPS"]
