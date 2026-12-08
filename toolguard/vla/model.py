"""MiniVLA: camera image + instruction + gripper state -> the next few arm actions.

    image        -> CLIP ViT-B/16 vision tower (fine-tuned)      -> 197 tokens
    instruction  -> CLIP text tower (frozen)                     -> up to 77 tokens
    gripper state (position, wrist, open/closed)                 -> 1 token
    `chunk` learned queries cross-attend to those tokens in a small transformer decoder;
    each query is regressed (L1 loss) to one 5-d target: where the gripper should be after that
    step (x, y, z, wrist angle) and whether it should be closed. `ArmEnv.action_toward` turns a
    target into the motion for one control step, so the policy outputs `chunk` steps at once.

About 150 M parameters, of which the 63 M text tower is frozen. It fits an 8 GB GPU for training
(mixed precision, batch 32) and runs a control step in a few milliseconds.

The pretrained parts know images and language; they have never seen robot data. Everything the
policy knows about acting comes from behaviour cloning on demonstrations from this one scene.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..armenv import ACTION_DIM, PROPRIO_DIM

CLIP = "openai/clip-vit-base-patch16"
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


class MiniVLA(nn.Module):
    def __init__(self, clip: str = CLIP, dim: int = 384, layers: int = 4, heads: int = 6, chunk: int = 8,
                 pretrained: bool = True):
        super().__init__()
        from transformers import CLIPConfig, CLIPModel, CLIPTokenizerFast

        self.config = {"clip": clip, "dim": dim, "layers": layers, "heads": heads, "chunk": chunk}
        model = CLIPModel.from_pretrained(clip) if pretrained else CLIPModel(CLIPConfig.from_pretrained(clip))
        self.vision, self.text = model.vision_model, model.text_model
        self.text.requires_grad_(False)
        self.tokenizer = CLIPTokenizerFast.from_pretrained(clip)
        vdim, tdim = self.vision.config.hidden_size, self.text.config.hidden_size

        self.image_proj = nn.Linear(vdim, dim)
        self.text_proj = nn.Linear(tdim, dim)
        self.proprio_proj = nn.Sequential(nn.Linear(PROPRIO_DIM, dim), nn.GELU(), nn.Linear(dim, dim))
        self.kind = nn.Parameter(torch.zeros(3, dim))  # marks a token as image, text or gripper state
        self.queries = nn.Parameter(torch.randn(chunk, dim) * 0.02)
        layer = nn.TransformerDecoderLayer(dim, heads, 4 * dim, dropout=0.1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, ACTION_DIM))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        self._text_cache: dict[str, torch.Tensor] = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self.text.eval()  # frozen
        return self

    # ----- inputs -------------------------------------------------------
    @torch.no_grad()
    def encode_text(self, phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token text features (B, L, tdim) and a mask of real tokens (B, L). Cached per phrase."""
        device = self.kind.device
        new = [p for p in dict.fromkeys(phrases) if p not in self._text_cache]
        if new:
            tok = self.tokenizer(new, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
            hidden = self.text(input_ids=tok.input_ids, attention_mask=tok.attention_mask).last_hidden_state
            for p, h, m in zip(new, hidden, tok.attention_mask):
                self._text_cache[p] = h[: int(m.sum())].float()
        feats = [self._text_cache[p].to(device) for p in phrases]
        length = max(len(f) for f in feats)
        out = torch.zeros(len(feats), length, feats[0].shape[-1], device=device)
        mask = torch.zeros(len(feats), length, dtype=torch.bool, device=device)
        for i, f in enumerate(feats):
            out[i, : len(f)], mask[i, : len(f)] = f, True
        return out, mask

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        """uint8 (B, H, W, 3) -> normalized float (B, 3, H, W)."""
        x = images.permute(0, 3, 1, 2).float() / 255.0
        return (x - self.mean) / self.std

    # ----- forward ------------------------------------------------------
    def forward(self, images: torch.Tensor, phrases: list[str], proprio: torch.Tensor) -> torch.Tensor:
        """images: uint8 (B, 224, 224, 3). Returns gripper targets (B, chunk, ACTION_DIM), not clipped."""
        text, text_mask = self.encode_text(phrases)
        img = self.vision(pixel_values=self.preprocess(images)).last_hidden_state
        tokens = torch.cat([
            self.image_proj(img) + self.kind[0],
            self.text_proj(text.to(img.dtype)) + self.kind[1],
            self.proprio_proj(proprio).unsqueeze(1) + self.kind[2],
        ], dim=1)
        pad = torch.cat([
            torch.zeros(img.shape[:2], dtype=torch.bool, device=img.device),
            ~text_mask,
            torch.zeros(len(img), 1, dtype=torch.bool, device=img.device),
        ], dim=1)
        queries = self.queries.unsqueeze(0).expand(len(img), -1, -1)
        return self.head(self.decoder(queries, tokens, memory_key_padding_mask=pad))

    @torch.no_grad()
    def act(self, image: np.ndarray, instruction: str, proprio: np.ndarray) -> np.ndarray:
        """One observation -> (chunk, ACTION_DIM) gripper targets in [-1, 1]."""
        device = self.kind.device
        img = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).to(device)
        prop = torch.from_numpy(proprio).unsqueeze(0).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = self(img, [instruction], prop)
        return out[0].float().clamp(-1, 1).cpu().numpy()

    # ----- checkpoints --------------------------------------------------
    def save(self, path: str | Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("text.")}
        torch.save(state, path / "model.pt")
        (path / "config.json").write_text(json.dumps({**self.config, **(extra or {})}, indent=2))

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "MiniVLA":
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        model = cls(**{k: cfg[k] for k in ("clip", "dim", "layers", "heads", "chunk")})
        missing, unexpected = model.load_state_dict(torch.load(path / "model.pt", map_location="cpu"), strict=False)
        bad = [k for k in missing if not k.startswith("text.")] + list(unexpected)
        if bad:
            raise RuntimeError(f"checkpoint does not match the model: {bad[:5]}")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return model.to(device).eval()
