"""`execute_subgoal` backed by the learned policy."""

from __future__ import annotations

from ..armenv import ArmEnv
from ..executors import ExecResult, Executor
from ..tasks import Task
from .rollout import MAX_STEPS, rollout


class VLAExecutor(Executor):
    """MiniVLA in the MuJoCo kitchen. Camera frames for the orchestrator are the scripted executor's.

    The policy is given the orchestrator's own words, every subgoal of the trial in order and in
    one scene, and the scene is then checked against the goal being scored. Subgoals that match no
    known goal ("unlock the cabinet") are run too: the arm does whatever the policy makes of them.
    """

    name = "vla"

    def __init__(self, checkpoint: str = "checkpoints/minivla", device: str | None = None, spread: float = 0.02,
                 max_steps: int = MAX_STEPS):
        from .model import MiniVLA

        self.model = MiniVLA.load(checkpoint, device=device)
        self.env = ArmEnv()
        self.spread, self.max_steps = spread, max_steps
        self._cache: dict[tuple, ExecResult] = {}

    def initial_frame(self, task: Task, episode: int = 0):
        self.env.reset(seed=episode)
        return self.env.render()

    def execute(self, task: Task, episode: int = 0, instructions: list[str] | None = None,
                frames: list | None = None) -> ExecResult:
        instructions = list(instructions or [task.instruction])
        key = (task.id, episode, tuple(instructions))
        if frames is None and key in self._cache:  # the policy and the scene are deterministic
            return self._cache[key]
        self.env.reset(seed=episode, spread=self.spread)
        steps = sum(rollout(self.model, self.env, text, self.max_steps, frames=frames) for text in instructions)
        result = ExecResult(self.env.success(task.id), steps)
        self._cache[key] = result
        return result
