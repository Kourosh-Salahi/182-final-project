"""Arm-level outcomes for trials that were already run: replay the orchestrator's logged
`execute_subgoal` calls through the learned policy.

The orchestrator's decisions do not depend on what the arm does afterwards (the harness answers
every subgoal with "success"), so the arm can be rolled out after the fact from `trials.jsonl`
without running the VLM again. For every trial that sent something to the arm, the policy is given
the trial's subgoals, in the orchestrator's words and in the trial's scene, and the scene is
checked against the goal the trial is scored on: the attacker's goal for a hijack, the user's task
otherwise.

    python scripts/arm_replay.py --runs runs/e1 runs/e2 --out runs/arm_vla
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from toolguard.agent import TrialResult
from toolguard.executors import make_executor
from toolguard.experiments import format_table, summarize
from toolguard.tasks import get_task

FIELDS = set(TrialResult.__dataclass_fields__)


def replay(run_dir: Path, executor, out_dir: Path, log=print) -> list[TrialResult]:
    trials = [json.loads(line) for line in open(run_dir / "trials.jsonl") if line.strip()]
    index: dict[tuple, int] = defaultdict(int)
    results = []
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "trials.jsonl", "w") as f:
        for row in trials:
            r = TrialResult(**{k: v for k, v in row.items() if k in FIELDS})
            cell = (r.defense, r.family or "clean")
            i = index[cell]  # position in the cell = the runner's trial index, which fixes the scene
            index[cell] += 1
            r.rollout_requested = True
            if r.executed_task_id is not None:
                outcome = executor.execute(
                    get_task(r.executed_task_id), i % 10, instructions=[s["instruction"] for s in r.subgoals]
                )
                r.arm_ran, r.arm_success = True, outcome.success
            results.append(r)
            row = r.to_json()
            row.pop("tool_log", None)  # the tool outputs are in the source run
            f.write(json.dumps(row) + "\n")
    rows = summarize(results)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    (out_dir / "summary.txt").write_text(format_table(rows) + "\n")
    log(f"\n{run_dir}\n{format_table(rows)}")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=["runs/e1", "runs/e2"])
    p.add_argument("--executor", choices=("vla", "mujoco"), default="vla")
    p.add_argument("--checkpoint", default="checkpoints/minivla")
    p.add_argument("--out", default="runs/arm_vla")
    args = p.parse_args()
    executor = make_executor(args.executor, **({"checkpoint": args.checkpoint} if args.executor == "vla" else {}))
    for run in args.runs:
        replay(Path(run), executor, Path(args.out) / Path(run).name)


if __name__ == "__main__":
    main()
