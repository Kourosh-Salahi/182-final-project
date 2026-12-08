"""Behaviour cloning for MiniVLA."""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .data import Demos
from .lang import HELD_OUT, TRAIN
from .model import MiniVLA
from .rollout import evaluate

def augment(img: np.ndarray, gain: float) -> np.ndarray:
    """Brightness change only. The camera is fixed and the policy has to read positions off the
    image to within a centimetre (about two pixels), so the image is never shifted or cropped."""
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def train(
    data: str | list[str],
    out: str,
    steps: int = 12000,
    batch_size: int = 32,
    lr: float = 3e-4,
    vision_lr: float = 2e-5,
    warmup: int = 500,
    chunk: int = 8,
    eval_every: int = 3000,
    eval_episodes: int = 3,
    seed: int = 0,
    device: str | None = None,
    init: str | None = None,
    log=print,
) -> MiniVLA:
    """Train on the demonstrations in `data` (one .npz or several). `init` starts from a saved
    MiniVLA checkpoint instead of from the pretrained CLIP towers alone."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    demos = Demos(data, chunk=chunk)
    model = (MiniVLA.load(init, device=str(device)) if init else MiniVLA(chunk=chunk)).to(device)
    vision = [p for n, p in model.named_parameters() if n.startswith("vision.")]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("vision.")]
    opt = torch.optim.AdamW([{"params": vision, "lr": vision_lr}, {"params": rest, "lr": lr}], weight_decay=0.01)
    base = [vision_lr, lr]
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    n_train = sum(p.numel() for p in vision + rest)
    log(f"{len(demos)} frames, {n_train / 1e6:.0f}M trainable parameters, device {device}")

    pool = ThreadPoolExecutor(8)
    history: list[dict] = []
    running, t0 = 0.0, time.time()
    model.train()
    for step in range(1, steps + 1):
        scale = step / warmup if step <= warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))
        for group, b in zip(opt.param_groups, base):
            group["lr"] = b * scale
        idx = rng.integers(0, len(demos), batch_size)
        gains = rng.uniform(0.85, 1.15, batch_size)
        images = list(pool.map(lambda ig: augment(demos.image(ig[0]), ig[1]), zip(idx, gains)))  # JPEG decoding
        images = torch.from_numpy(np.stack(images)).to(device)
        phrases = [str(rng.choice(TRAIN[int(demos.task[i])])) for i in idx]
        proprio = torch.from_numpy(demos.proprio[idx]).to(device)
        target = torch.from_numpy(np.stack([demos.target(i) for i in idx])).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            pred = model(images, phrases, proprio)
        loss = (pred.float() - target).abs().mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(vision + rest, 1.0)
        scaler.step(opt)
        scaler.update()
        running += loss.item()

        if step % 100 == 0:
            entry = {"step": step, "loss": running / 100, "minutes": (time.time() - t0) / 60}
            running = 0.0
            if step % eval_every == 0 or step == steps:
                model.eval()
                entry["success"] = evaluate(model, episodes=eval_episodes)["rate"]
                entry["success_held_out_wording"] = evaluate(model, HELD_OUT, episodes=1)["rate"]
                model.train()
                model.save(out, {"step": step})
            history.append(entry)
            log(json.dumps(entry))
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "train_log.json").write_text(json.dumps(history))
    model.eval()
    model.save(out, {"step": steps, "frames": len(demos), "trainable_parameters": n_train})
    return model
