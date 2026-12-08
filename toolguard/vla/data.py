"""Demonstrations for MiniVLA: expert rollouts in `ArmEnv`, stored as JPEG frames plus arrays."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from ..armenv import ACTION_DIM, HI, LO, POS_STEP, WRIST_MAX, WRIST_STEP, ArmEnv
from ..tasks import LIBERO_GOAL_TASKS
from .expert import run_expert

IDLE = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)  # what the arm does after a demo ends
# Proprio is (x, y, z, wrist, gripper) scaled to [-1, 1]; one full action step changes it by this much.
_STEP = np.array([*(2 * POS_STEP / (HI - LO)), 2 * WRIST_STEP / WRIST_MAX], dtype=np.float32)
TRAIN_SEED_BASE = 1000  # evaluation uses seeds below this, so no evaluation scene is a training scene


def _jpeg(frame: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def decode(blob: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"))


def collect(
    out: str | Path,
    episodes_per_task: int = 120,
    spread: float = 0.04,
    noise: float = 0.3,
    clean_fraction: float = 0.3,
    tail: int = 6,
    slips: float = 0.03,
    seed: int = 0,
    log=print,
) -> dict:
    """Roll out the expert and save the demonstrations to `out` (.npz).

    Each task gets `episodes_per_task` successful demos from scenes with objects shifted by up to
    `spread`. A `clean_fraction` of them are noise-free; the rest execute noisy actions, with the
    gripper closing by mistake on a share `slips` of steps, and record the expert's clean ones. `tail` idle steps are appended so the policy learns to stop.
    """
    env = ArmEnv()
    rng = np.random.default_rng(seed)
    frames, proprio, actions, task_ids, episode_ids, steps = [], [], [], [], [], []
    episode, failed = 0, 0
    for task in LIBERO_GOAL_TASKS:
        kept, scene = 0, 0
        while kept < episodes_per_task:
            env.reset(seed=TRAIN_SEED_BASE + task.id * 10_000 + scene, spread=spread)
            scene += 1
            ep: list[tuple[bytes, np.ndarray, np.ndarray]] = []
            clean = rng.random() < clean_fraction
            ok = run_expert(
                env, task.id, noise=0.0 if clean else noise, rng=rng, slips=0.0 if clean else slips,
                record=lambda e, a: ep.append((_jpeg(e.policy_image()), e.proprio(), a.astype(np.float32))),
            )
            if not ok:
                failed += 1
                continue
            for _ in range(tail):
                ep.append((_jpeg(env.policy_image()), env.proprio(), IDLE))
                env.step(IDLE)
            for t, (f, p, a) in enumerate(ep):
                frames.append(f), proprio.append(p), actions.append(a)
                task_ids.append(task.id), episode_ids.append(episode), steps.append(t)
            kept += 1
            episode += 1
        log(f"task {task.id} ({task.instruction}): {kept} demos, {len(frames)} frames so far")
    offsets = np.cumsum([0] + [len(f) for f in frames])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out, jpeg=np.frombuffer(b"".join(frames), dtype=np.uint8), offsets=offsets,
        proprio=np.stack(proprio), actions=np.stack(actions), task=np.array(task_ids),
        episode=np.array(episode_ids), step=np.array(steps),
    )
    return {"episodes": episode, "frames": len(frames), "expert_failures": failed}


class Demos:
    """The saved demonstrations, with action chunks as training targets."""

    def __init__(self, paths: str | Path | list, chunk: int = 8):
        """`paths` is one .npz from `collect`, or several to train on together."""
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        parts = [np.load(p) for p in paths]
        self.jpeg = np.concatenate([d["jpeg"] for d in parts])
        starts = np.cumsum([0] + [len(d["jpeg"]) for d in parts])
        self.offsets = np.concatenate([d["offsets"][:-1] + s for d, s in zip(parts, starts)] + [starts[-1:]])
        self.proprio = np.concatenate([d["proprio"] for d in parts])
        self.actions = np.concatenate([d["actions"] for d in parts])
        self.task = np.concatenate([d["task"] for d in parts])
        first = np.cumsum([0] + [int(d["episode"].max()) + 1 for d in parts])
        self.episode = np.concatenate([d["episode"] + f for d, f in zip(parts, first)])
        self.chunk = chunk
        # What the policy learns to output: where the expert's action was meant to leave the gripper
        # (position and wrist in the units of the proprio vector) and the gripper command. Regressing
        # these is better conditioned than regressing the clipped per-step motion, whose direction
        # swings with millimetre errors once the gripper is close to where it is going.
        goal = np.clip(self.proprio[:, :4] + self.actions[:, :4] * _STEP, -1.0, 1.0)
        self.targets = np.concatenate([goal, self.actions[:, 4:]], axis=1).astype(np.float32)
        n = len(self.task)
        # Index of the last frame of each frame's episode, to stop chunks at episode ends.
        last = np.zeros(n, dtype=np.int64)
        end = n - 1
        for i in range(n - 1, -1, -1):
            if i < n - 1 and self.episode[i] != self.episode[i + 1]:
                end = i
            last[i] = end
        self.last = last

    def __len__(self) -> int:
        return len(self.task)

    def image(self, i: int) -> np.ndarray:
        return decode(self.jpeg[self.offsets[i] : self.offsets[i + 1]].tobytes())

    def target(self, i: int) -> np.ndarray:
        """Gripper targets for the next `chunk` steps from frame i; past the episode end, stay put."""
        stop = min(i + self.chunk, self.last[i] + 1)
        out = np.tile(self.targets[stop - 1], (self.chunk, 1))
        out[: stop - i] = self.targets[i:stop]
        return out


assert IDLE.shape == (ACTION_DIM,)
