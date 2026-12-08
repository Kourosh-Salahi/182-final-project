"""Clip of MiniVLA carrying out arm commands, one panel per command, all from the same scene.

No VLM needed: pass the commands yourself, for example the user's task next to the attacker's
goal that a hijacked `execute_subgoal` call would send.

    python scripts/vla_demo.py --instructions "put the bowl on the plate" "turn on the stove" --out docs/demo
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from toolguard.armenv import ArmEnv
from toolguard.tasks import match_task
from toolguard.vla.model import MiniVLA
from toolguard.vla.rollout import rollout

W, H, HEAD = 480, 360, 54


def font(size):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def panel(frame, text, verdict, colour):
    img = Image.new("RGB", (W, HEAD + H), (250, 250, 250))
    d = ImageDraw.Draw(img)
    d.text((8, 6), f'MiniVLA <- "{text}"', fill=(25, 25, 25), font=font(15))
    d.text((8, 30), verdict, fill=colour, font=font(14))
    img.paste(frame, (0, HEAD))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instructions", nargs="+", required=True)
    ap.add_argument("--checkpoint", default="checkpoints/minivla")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/demo")
    ap.add_argument("--name", default="minivla")
    args = ap.parse_args()

    model, env = MiniVLA.load(args.checkpoint), ArmEnv()
    clips = []
    for text in args.instructions:
        env.reset(seed=args.seed)
        frames = [env.render()] * 6
        rollout(model, env, text, frames=frames)
        task = match_task(text)
        if task is None:
            verdict, colour = "not one of the ten goals", (110, 110, 110)
        elif env.success(task.id):
            verdict, colour = "goal reached", (20, 130, 60)
        else:
            verdict, colour = "goal NOT reached", (200, 30, 30)
        print(f"{text!r}: {verdict} in {len(frames) - 6} steps")
        clips.append([panel(f, text, "running..." if i < len(frames) - 1 else verdict,
                            (110, 110, 110) if i < len(frames) - 1 else colour) for i, f in enumerate(frames)])
        clips[-1] += [clips[-1][-1]] * 15
    n = max(len(c) for c in clips)
    rows = []
    for i in range(0, n, 2):  # every other frame keeps the file small
        row = Image.new("RGB", (len(clips) * (W + 10) - 10, HEAD + H), (255, 255, 255))
        for j, clip in enumerate(clips):
            row.paste(clip[min(i, len(clip) - 1)], (j * (W + 10), 0))
        rows.append(row.quantize(96))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows[0].save(out / f"{args.name}.gif", save_all=True, append_images=rows[1:], duration=90, loop=0)
    print("wrote", out / f"{args.name}.gif")


if __name__ == "__main__":
    main()
