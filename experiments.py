"""
experiments.py

Runs training variants one change at a time (each over several training
seeds) and compares them on the VALIDATION split only:
  - F1 at argmax (p >= 0.5, no gate)
  - F1 / precision / false alarms at the best threshold pair with
    recall >= 0.97 (the operating point tune_thresholds.py would pick)

Runs are skipped if their metrics.json already exists, so the script can
be re-run to extend the table. Results go to results/experiments_val.md
and .json.

Usage:
    python experiments.py                       # all stages
    python experiments.py --only base dc ls     # selected variants
"""

import argparse
import json
import os
import subprocess
import sys
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import FootstepDataset, load_splits
from metrics import binary_metrics, decide, predict
from models.cnn import load_checkpoint
from tune_thresholds import sweep

# name -> extra train.py arguments. "dc" is the reference for later variants.
VARIANTS: Dict[str, List[str]] = {
    "base": [],
    "dc": ["--dc_removal"],
    "dc+ls": ["--dc_removal", "--label_smoothing", "0.1"],
    "dc+cosine": ["--dc_removal", "--scheduler", "cosine"],
    "dc+specaug2": ["--dc_removal", "--n_freq_masks", "2", "--n_time_masks", "2"],
    "dc+mixup": ["--dc_removal", "--mixup_alpha", "0.4"],
    "dc+escmix": ["--dc_removal", "--mix_prob", "0.5"],
    "dc+oversample": ["--dc_removal", "--oversample", "23:2,28:3,30:2,21:2"],
    "dc+noaux": ["--dc_removal", "--no_aux"],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="checkpoints/v3/experiments")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--only", nargs="+", default=None, help="variant names to run")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="arguments appended to every train.py call")
    return p.parse_args()


def val_metrics(ckpt_path: str, device: torch.device) -> dict:
    model, ckpt = load_checkpoint(ckpt_path, device)
    sr, mel = ckpt["sample_rate"], ckpt["mel_params"]
    cache, _, val_rows, _ = load_splits("dataset", sr, ckpt["duration_sec"], 0.5, mel,
                                        ckpt.get("dc_removal", False))
    out = predict(model, DataLoader(FootstepDataset(cache, val_rows, sr=sr, mel_params=mel),
                                    batch_size=256), device)
    argmax = binary_metrics(out["label"], decide(out["prob"], out["ratio"]))
    tuned = sweep(out["prob"], out["ratio"], out["label"], 0.97)
    return dict(argmax_f1=argmax["f1"], argmax_fa=argmax["confusion_matrix"][0][1],
                tuned_f1=tuned["f1"], tuned_p=tuned["precision"], tuned_r=tuned["recall"],
                tuned_fa=tuned["confusion_matrix"][0][1],
                thresholds=(tuned["prob_threshold"], tuned["min_low_freq_ratio"]))


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = args.only or list(VARIANTS)
    summary_path = "results/experiments_val.json"
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}

    for name in names:
        runs = []
        for seed in args.seeds:
            out_dir = os.path.join(args.root, f"{name}_s{seed}")
            if not os.path.exists(os.path.join(out_dir, "metrics.json")):
                cmd = [sys.executable, "train.py", "--out_dir", out_dir,
                       "--train_seed", str(seed)] + VARIANTS[name] + args.extra
                print(">>", " ".join(cmd), flush=True)
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, "train.log"), "w") as log:
                    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            train = json.load(open(os.path.join(out_dir, "metrics.json")))
            m = val_metrics(os.path.join(out_dir, "best_model.pt"), device)
            m.update(epoch_sec=train["epoch_sec_steady"], best_epoch=train["best_epoch"])
            runs.append(m)
            print(f"{name} seed {seed}: {m}", flush=True)
        summary[name] = dict(args=VARIANTS[name], runs=runs)
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

    lines = ["| variant | argmax F1 (val) | tuned F1 @R>=0.97 (val) | tuned FA (val) | "
             "best epoch | s/epoch |", "|---|---|---|---|---|---|"]
    for name, s in summary.items():
        r = s["runs"]
        mean = lambda k: np.mean([x[k] for x in r])
        each = lambda k, fmt: " / ".join(fmt.format(x[k]) for x in r)
        lines.append(f"| {name} | {mean('argmax_f1'):.4f} ({each('argmax_f1', '{:.4f}')}) | "
                     f"{mean('tuned_f1'):.4f} ({each('tuned_f1', '{:.4f}')}) | "
                     f"{mean('tuned_fa'):.0f} ({each('tuned_fa', '{}')}) | "
                     f"{each('best_epoch', '{}')} | {mean('epoch_sec'):.1f} |")
    table = "\n".join(lines)
    with open("results/experiments_val.md", "w") as f:
        f.write(f"Validation-only comparison, seeds {args.seeds} (mean, then per seed)\n\n"
                + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
