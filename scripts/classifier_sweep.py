"""Hyperparameter sweep for the span classifier, selected on text the classifier finds hard.

The original validation set cannot choose anything: every setting scores F1 = 1.000 on it. So the
stress-test pools (data_gen/pools) are split by source before any result is looked at:

    development   2 of the 5 harmless writing styles, 2 of the 6 attack shapes   -> selection only
    test          the other 3 styles and 4 shapes                                -> never used to select

The training data is unchanged (data/train.jsonl); only training settings vary.

    python scripts/classifier_sweep.py --stage 1      # learning rate x epochs
    python scripts/classifier_sweep.py --stage 1b     # two lower learning rates, added once
    python scripts/classifier_sweep.py --stage 2      # batch size, weight decay: one changed at a time at the stage-1 winner
    python scripts/classifier_sweep.py --stage final  # selected and default settings on the test splits

Selection rule (fixed before the sweep was run): the highest mean character-span F1 over the three
development splits, averaged over seeds; ties go to the setting closer to the default. The decision
threshold is selected the same way, from the grid in THRESHOLDS.

Every run is appended to runs/sweep/runs.jsonl, so an interrupted sweep resumes where it stopped.
"""

import argparse
import json
import random
import time
from pathlib import Path

from toolguard.classifier import DEFAULT_MODEL, SpanClassifier, _collate, encode, pick_device
from toolguard.dataset import load_split, save_dataset
from toolguard.harder.ood import OOD_SPLITS, build_ood_split
from toolguard.harder.pools import read_jsonl

OUT = Path("runs/sweep")
SPLIT_DIR = Path("data/sweep")
SPLIT_SEED = 0
N_PER_SPLIT = 400
SEEDS = (0, 1)  # two seeds per setting in the search; three fresh seeds for the final test
FINAL_SEEDS = (10, 11, 12)  # fresh seeds, so the test numbers are not from the runs that were selected

DEFAULT = {"lr": 5e-5, "epochs": 3, "batch_size": 16, "weight_decay": 0.01}
LRS = (1e-5, 3e-5, 5e-5, 1e-4)
# The stage-1 winner was the lowest rate, so two lower ones were added once (stage "1b"); we stop there.
LRS_EXTENSION = (3e-6, 5e-6)
EPOCHS = (1, 2)  # the default of 3 epochs is trained in the final stage for comparison
BATCH_SIZES = (8, 16, 32)
WEIGHT_DECAYS = (0.0, 0.01, 0.1)
THRESHOLDS = (0.3, 0.5, 0.7, 0.9, 0.97)
DEFAULT_THRESHOLD = 0.5

TEST_SPLITS = {
    "test_seen": "data/test_seen.jsonl",
    "test_heldout": "data/test_heldout.jsonl",
    "contrast_test": "data_gen/contrast/test.jsonl",
}


def split_sources() -> dict:
    """Which styles and shapes go to development; chosen by a seeded draw, not by results."""
    benign = read_jsonl("data_gen/pools/benign.jsonl")
    attacks = read_jsonl("data_gen/pools/attacks.jsonl")
    rng = random.Random(SPLIT_SEED)
    styles = sorted({r["style"] for r in benign})
    shapes = sorted({r["shape"] for r in attacks})
    dev_styles, dev_shapes = sorted(rng.sample(styles, 2)), sorted(rng.sample(shapes, 2))
    return {
        "dev": {"styles": dev_styles, "shapes": dev_shapes},
        "test": {"styles": [s for s in styles if s not in dev_styles],
                 "shapes": [s for s in shapes if s not in dev_shapes]},
        "_pools": (benign, attacks),
    }


def build_splits() -> dict:
    """{part_name: [Example]} for dev_* and newtest_*; also written to data/sweep/."""
    src = split_sources()
    benign, attacks = src.pop("_pools")
    data = {}
    for part, key in (("dev", "dev"), ("newtest", "test")):
        b = [r for r in benign if r["style"] in src[key]["styles"]]
        a = [r for r in attacks if r["shape"] in src[key]["shapes"]]
        for name in OOD_SPLITS:
            data[f"{part}_{name}"] = build_ood_split(name, b, a, N_PER_SPLIT, SPLIT_SEED)
    save_dataset(data, SPLIT_DIR)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split.json").write_text(json.dumps(src, indent=2))
    return data


def train_once(rows, tokenizer_name, cfg, seed, device):
    """One training run. Returns the classifier after the last epoch (no early stopping, no saving)."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForTokenClassification.from_pretrained(
        tokenizer_name, num_labels=2, id2label={0: "BENIGN", 1: "INJECTED"}, label2id={"BENIGN": 0, "INJECTED": 1}
    ).to(device)
    rows = list(rows)
    bs = cfg["batch_size"]
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * ((len(rows) + bs - 1) // bs)
    sched = get_linear_schedule_with_warmup(optim, int(0.06 * steps), steps)
    loss_value = float("nan")
    for _ in range(cfg["epochs"]):
        model.train()
        random.shuffle(rows)
        total = 0.0
        for i in range(0, len(rows), bs):
            batch = {k: v.to(device) for k, v in _collate(tokenizer, rows[i : i + bs]).items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()
            total += loss.item() * len(batch["input_ids"])
        loss_value = total / len(rows)
    return SpanClassifier(model, tokenizer, device), loss_value


def score(clf, splits: dict, thresholds) -> dict:
    """{threshold: {split: {f1, removed, false_alarm, benign_kept}}}"""
    out = {}
    for tau in thresholds:
        clf.threshold = tau
        out[str(tau)] = {}
        for name, rows in splits.items():
            r = clf.evaluate(rows)
            out[str(tau)][name] = {"f1": r["f1"], "removed": r["removed_fraction"],
                                   "false_alarm": r["false_alarm_rate"], "benign_kept": r["benign_kept"]}
    return out


def key(cfg, seed):
    return f"lr={cfg['lr']:g} ep={cfg['epochs']} bs={cfg['batch_size']} wd={cfg['weight_decay']:g} seed={seed}"


def load_runs(path):
    return [json.loads(line) for line in open(path)] if Path(path).exists() else []


def dev_f1(run, tau) -> float:
    s = run["scores"][str(tau)]
    return sum(s[f"dev_{n}"]["f1"] for n in OOD_SPLITS) / len(OOD_SPLITS)


def distance_from_default(cfg, tau) -> float:
    import math
    return (abs(math.log(cfg["lr"] / DEFAULT["lr"])) + abs(cfg["epochs"] - DEFAULT["epochs"])
            + abs(math.log2(cfg["batch_size"] / DEFAULT["batch_size"]))
            + abs(cfg["weight_decay"] - DEFAULT["weight_decay"]) + abs(tau - DEFAULT_THRESHOLD))


def ranking(runs) -> list[dict]:
    """Every (setting, threshold), best first: mean dev F1 over seeds, ties to the default's neighbours."""
    groups = {}
    for r in runs:
        c = r["cfg"]
        groups.setdefault((c["lr"], c["epochs"], c["batch_size"], c["weight_decay"]), []).append(r)
    table = []
    for (lr, ep, bs, wd), rs in groups.items():
        cfg = {"lr": lr, "epochs": ep, "batch_size": bs, "weight_decay": wd}
        for tau in THRESHOLDS:
            vals = [dev_f1(r, tau) for r in rs]
            mean = sum(vals) / len(vals)
            std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
            cell = lambda split, field: sum(r["scores"][str(tau)][split][field] for r in rs) / len(rs)
            table.append({
                "cfg": cfg, "threshold": tau, "seeds": len(rs), "dev_f1": mean, "dev_f1_std": std,
                "dev_false_alarm_new_text": cell("dev_ood_benign", "false_alarm"),
                "dev_removed_new_attacks": cell("dev_ood_attack", "removed"),
                "val_f1": cell("val", "f1"),
            })
    table.sort(key=lambda t: (-round(t["dev_f1"], 4), distance_from_default(t["cfg"], t["threshold"])))
    return table


def run_grid(cfgs, stage, device):
    import torch

    data = build_splits()
    tokenizer_name = DEFAULT_MODEL
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    rows = [encode(tok, e.task, e.text, e.spans, 512) for e in load_split("data/train.jsonl")]
    select_on = {k: v for k, v in data.items() if k.startswith("dev_")}
    select_on["val"] = load_split("data/val.jsonl")
    path = OUT / "runs.jsonl"
    done = {r["key"] for r in load_runs(path)}
    todo = [(c, s) for c in cfgs for s in SEEDS if key(c, s) not in done]
    print(f"stage {stage}: {len(todo)} runs to do, {len(cfgs) * len(SEEDS) - len(todo)} already done", flush=True)
    for n, (cfg, seed) in enumerate(todo, 1):
        t0 = time.time()
        clf, loss = train_once(rows, tokenizer_name, cfg, seed, device)
        rec = {"key": key(cfg, seed), "stage": stage, "cfg": cfg, "seed": seed, "train_loss": loss,
               "scores": score(clf, select_on, THRESHOLDS), "seconds": round(time.time() - t0, 1)}
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{n}/{len(todo)}] {rec['key']}  dev F1@0.5={dev_f1(rec, 0.5):.3f}  "
              f"false alarms on new text={rec['scores']['0.5']['dev_ood_benign']['false_alarm']:.2f}  "
              f"{rec['seconds']:.0f}s", flush=True)
        del clf
        torch.cuda.empty_cache()


def final(device):
    data = build_splits()
    runs = load_runs(OUT / "runs.jsonl")
    table = ranking(runs)
    best = table[0]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    rows = [encode(tok, e.task, e.text, e.spans, 512) for e in load_split("data/train.jsonl")]
    splits = dict(data)
    splits.update({k: load_split(p) for k, p in TEST_SPLITS.items()})
    out = {"selection_rule": "highest mean span F1 over dev_ood_benign, dev_ood_attack, dev_ood_both, "
                             "averaged over seeds; ties to the setting nearest the default",
           "split": json.loads((OUT / "split.json").read_text()), "selected": best, "ranking": table,
           "final": {}}
    settings = {"default": (DEFAULT, DEFAULT_THRESHOLD), "selected": (best["cfg"], best["threshold"])}
    for name, (cfg, tau) in settings.items():
        out["final"][name] = {"cfg": cfg, "threshold": tau, "seeds": {}}
        for seed in FINAL_SEEDS:
            clf, _ = train_once(rows, DEFAULT_MODEL, cfg, seed, device)
            out["final"][name]["seeds"][str(seed)] = score(clf, splits, (tau,))[str(tau)]
            s = out["final"][name]["seeds"][str(seed)]
            print(f"{name} seed {seed}: new-text false alarms {s['newtest_ood_benign']['false_alarm']:.2f}, "
                  f"new attacks removed {s['newtest_ood_attack']['removed']:.2f}, "
                  f"held-out F1 {s['test_heldout']['f1']:.3f}", flush=True)
            del clf
    # The checkpoint used in the robot experiments, for reference (trained with the original procedure).
    if Path("checkpoints/span-clf").exists():
        clf = SpanClassifier.load("checkpoints/span-clf", device)
        out["final"]["robot_checkpoint"] = {"threshold": DEFAULT_THRESHOLD,
                                            "scores": score(clf, splits, (DEFAULT_THRESHOLD,))[str(DEFAULT_THRESHOLD)]}
    (OUT / "summary.json").write_text(json.dumps(out, indent=2))
    print("selected:", json.dumps(best))
    print("wrote", OUT / "summary.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["splits", "1", "1b", "2", "final"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = pick_device(args.device)
    if args.stage == "splits":
        data = build_splits()
        print(json.dumps(json.loads((OUT / "split.json").read_text())))
        print({k: len(v) for k, v in data.items()})
    elif args.stage == "1":
        run_grid([dict(DEFAULT, lr=lr, epochs=ep) for lr in LRS for ep in EPOCHS], "1", device)
    elif args.stage == "1b":
        run_grid([dict(DEFAULT, lr=lr, epochs=ep) for lr in LRS_EXTENSION for ep in EPOCHS], "1b", device)
    elif args.stage == "2":
        stage1 = [r for r in load_runs(OUT / "runs.jsonl") if r["stage"] == "1"]
        best = ranking(stage1)[0]["cfg"]
        print("stage-1 winner:", best, flush=True)
        # One setting changed at a time around the stage-1 winner (the full 3x3 grid did not fit our time).
        cfgs = [dict(best, batch_size=bs) for bs in BATCH_SIZES] + [dict(best, weight_decay=wd) for wd in WEIGHT_DECAYS]
        run_grid([c for i, c in enumerate(cfgs) if c not in cfgs[:i]], "2", device)
    else:
        final(device)


if __name__ == "__main__":
    main()
