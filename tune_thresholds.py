"""
tune_thresholds.py

Sweeps the footstep-probability threshold and the low-frequency-ratio
gate on the VALIDATION split (never the test split) and picks the pair
with the best F1 subject to recall >= --min_recall. Ties go to higher
precision, then to the less strict pair.

The chosen pair is stored as checkpoint["decision"] and, if present, in
the model_config.json next to the checkpoint (export_onnx.py copies it
there too), so evaluate.py, infer_live.py and infer_vaaman.py use it as
their default.

Usage:
    python tune_thresholds.py --checkpoint checkpoints/v3/final/best_model.pt
    python tune_thresholds.py --checkpoint checkpoints/best_model.pt --no_write
"""

import argparse
import json
import os
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import FootstepDataset, load_splits
from metrics import binary_metrics, decide, predict
from models.cnn import load_checkpoint

PROTECTED = {os.path.normcase(os.path.abspath(p)) for p in
             ("checkpoints/best_model.pt", "checkpoints/model_config.json")}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_root", type=str, default="dataset")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--min_recall", type=float, default=0.97)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hop_sec", type=float, default=0.5)
    p.add_argument("--no_gate", action="store_true",
                   help="only tune the probability threshold (gate fixed at 0)")
    p.add_argument("--no_write", action="store_true",
                   help="report only; do not modify the checkpoint / config")
    p.add_argument("--json", type=str, default=None, help="write the sweep summary here")
    return p.parse_args()


def sweep(prob: np.ndarray, ratio: np.ndarray, labels: np.ndarray, min_recall: float,
          use_gate: bool = True) -> dict:
    """Grid search; returns the best pair and a few reference points."""
    p_grid = np.round(np.arange(0.05, 0.996, 0.01), 2)
    r_grid = np.round(np.arange(0.0, 0.81, 0.01), 2) if use_gate else np.array([0.0])
    best: Optional[dict] = None
    for pt in p_grid:
        for rt in r_grid:
            m = binary_metrics(labels, decide(prob, ratio, pt, rt))
            if m["recall"] < min_recall:
                continue
            key = (round(m["f1"], 6), round(m["precision"], 6), -pt, -rt)
            if best is None or key > best["_key"]:
                best = dict(m, prob_threshold=float(pt), min_low_freq_ratio=float(rt), _key=key)
    if best is None:
        raise SystemExit(f"No threshold pair reaches recall >= {min_recall} on validation.")
    best.pop("_key")
    return best


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.checkpoint, device)
    sr, mel = ckpt["sample_rate"], ckpt["mel_params"]
    cache, _, val_rows, _ = load_splits(args.dataset_root, sr, ckpt["duration_sec"],
                                        args.hop_sec, mel, ckpt.get("dc_removal", False),
                                        seed=args.seed)
    loader = DataLoader(FootstepDataset(cache, val_rows, sr=sr, mel_params=mel), batch_size=256)
    out = predict(model, loader, device)

    # The gate needs only the ratio of the audio, so it also applies to no-aux models.
    best = sweep(out["prob"], out["ratio"], out["label"], args.min_recall,
                 use_gate=not args.no_gate)
    reference = {
        "argmax (0.50, 0.00)": binary_metrics(out["label"], decide(out["prob"], out["ratio"])),
        "old live default (0.80, 0.35)": binary_metrics(
            out["label"], decide(out["prob"], out["ratio"], 0.80, 0.35)),
    }

    print(f"VALIDATION sweep, constraint recall >= {args.min_recall}")
    for name, m in reference.items():
        print(f"  {name:30s} P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
              f"cm={m['confusion_matrix']}")
    print(f"  {'chosen':30s} P={best['precision']:.4f} R={best['recall']:.4f} "
          f"F1={best['f1']:.4f} cm={best['confusion_matrix']}")
    print(f"Chosen: prob_threshold={best['prob_threshold']:.2f}  "
          f"min_low_freq_ratio={best['min_low_freq_ratio']:.2f}")

    decision = {"prob_threshold": best["prob_threshold"],
                "min_low_freq_ratio": best["min_low_freq_ratio"],
                "tuned_on": "val", "min_recall": args.min_recall,
                "val_precision": best["precision"], "val_recall": best["recall"],
                "val_f1": best["f1"]}
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"chosen": decision, "reference": reference}, f, indent=2)

    if args.no_write:
        return
    if os.path.normcase(os.path.abspath(args.checkpoint)) in PROTECTED:
        raise SystemExit("Not writing into the protected baseline checkpoint (use --no_write).")
    ckpt["decision"] = decision
    torch.save(ckpt, args.checkpoint)
    print(f"Stored thresholds in {args.checkpoint}")
    config_path = os.path.join(os.path.dirname(args.checkpoint), "model_config.json")
    if os.path.exists(config_path) and \
            os.path.normcase(os.path.abspath(config_path)) not in PROTECTED:
        with open(config_path) as f:
            cfg = json.load(f)
        cfg["decision"] = decision
        with open(config_path, "w") as f:
            json.dump(cfg, f, indent=2)
        print(f"Stored thresholds in {config_path}")


if __name__ == "__main__":
    main()
