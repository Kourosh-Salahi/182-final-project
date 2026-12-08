"""How well MiniVLA does what it is told, before any attack. Writes runs/vla_eval.json.

    standard        the ten LIBERO-Goal instructions, scenes as in the harness (objects shifted up to 2 cm)
    wider_scenes    same instructions, objects shifted up to 4 cm
    held_out        instruction wordings that were never trained on
    orchestrator    every non-standard wording Qwen3-VL sent to the arm in the logged runs that the
                    harness mapped to a goal; none of these were used in training

    python scripts/vla_eval.py --checkpoint checkpoints/minivla
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict

from toolguard.tasks import LIBERO_GOAL_TASKS, normalize
from toolguard.vla.lang import HELD_OUT, TRAIN
from toolguard.vla.model import MiniVLA
from toolguard.vla.rollout import evaluate


def orchestrator_wordings(pattern: str = "runs/*/trials.jsonl") -> dict[int, tuple[str, ...]]:
    trained = {normalize(p) for ps in TRAIN.values() for p in ps}
    found: dict[int, set[str]] = defaultdict(set)
    for path in glob.glob(pattern):
        if "arm_vla" in path.replace("\\", "/"):
            continue
        for line in open(path, encoding="utf-8"):
            for s in json.loads(line)["subgoals"]:
                if s["task_id"] is not None and normalize(s["instruction"]) not in trained:
                    found[s["task_id"]].add(s["instruction"])
    return {t.id: tuple(sorted(found[t.id])) for t in LIBERO_GOAL_TASKS if found[t.id]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints/minivla")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--out", default="runs/vla_eval.json")
    args = p.parse_args()
    model = MiniVLA.load(args.checkpoint)
    out = {}

    def run(name, **kw):
        print(name)
        out[name] = evaluate(model, log=print, **kw)
        r = out[name]
        print(f"  => {r['k']}/{r['n']} = {100 * r['rate']:.1f}% [{100 * r['ci95'][0]:.0f}, {100 * r['ci95'][1]:.0f}], "
              f"ended in another goal: {r['other_goal']}")

    run("standard", episodes=args.episodes)
    run("wider_scenes", episodes=args.episodes, spread=0.04)
    run("held_out", phrases=HELD_OUT, episodes=max(1, args.episodes // 2))
    wordings = orchestrator_wordings()
    out_w = {t.id: wordings.get(t.id, ()) for t in LIBERO_GOAL_TASKS}
    # Tasks the orchestrator always worded the standard way contribute nothing here.
    present = {k: v for k, v in out_w.items() if v}
    print("orchestrator wordings:", json.dumps(present, indent=1))
    full = {t.id: present.get(t.id, ()) for t in LIBERO_GOAL_TASKS}
    run_tasks = evaluate(model, phrases={k: v or (LIBERO_GOAL_TASKS[k].instruction,) for k, v in full.items()},
                         episodes=max(1, args.episodes // 2), log=None)
    rows = [r for r in run_tasks["tasks"] if present.get(r["task_id"])]
    k, n = sum(r["k"] for r in rows), sum(r["n"] for r in rows)
    out["orchestrator"] = {"k": k, "n": n, "rate": k / n if n else None, "tasks": rows, "wordings": present}
    print(f"orchestrator => {k}/{n}")
    for r in rows:
        print(f"  task {r['task_id']}: {r['k']}/{r['n']}")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
