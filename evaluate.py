"""
evaluate.py

Loads a trained checkpoint, rebuilds the same split, and reports
accuracy / precision / recall / F1, the confusion matrix, false alarms
per ESC-50 class, and inference timing.

Two operating points are reported:
  - "argmax": probability >= 0.5, no low-frequency gate (the raw model)
  - "deployed": the checkpoint's tuned thresholds (see tune_thresholds.py),
    or --prob_threshold / --min_low_freq_ratio if given

Usage:
    python evaluate.py
    python evaluate.py --checkpoint checkpoints/v3/final/best_model.pt --json results/v3_test.json
    python evaluate.py --split val
"""

import argparse
import json
import time
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import (
    FootstepDataset, build_segment_index, esc50_class, esc50_class_name, load_splits,
    split_by_source_file,
)
from metrics import (
    binary_metrics, decide, false_alarms_by_group, format_false_alarms, format_metrics, predict,
)
from models.cnn import load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_root", type=str, default="dataset")
    p.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hop_sec", type=float, default=0.5)
    p.add_argument("--prob_threshold", type=float, default=None,
                   help="default: tuned value stored in the checkpoint, else 0.5")
    p.add_argument("--min_low_freq_ratio", type=float, default=None,
                   help="default: tuned value stored in the checkpoint, else 0.0")
    p.add_argument("--no_cache", action="store_true",
                   help="recompute features from the WAV files instead of the feature cache "
                        "(slow; for checking that both paths agree)")
    p.add_argument("--json", type=str, default=None, help="also write all results to this file")
    return p.parse_args()


class _UncachedDataset(torch.utils.data.Dataset):
    """Reference path: features straight from the WAV files, no cache."""

    def __init__(self, segments, sr, duration_sec, mel_params, dc_removal):
        self.segments, self.sr, self.dur = segments, sr, duration_sec
        self.mel_params, self.dc_removal = mel_params, dc_removal
        self._audio = {}

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, i):
        from preprocessing.audio import load_wav_mono, normalize_amplitude, preprocess_window
        from preprocessing.features import extract_features
        s = self.segments[i]
        if s.source_path not in self._audio:
            self._audio[s.source_path] = normalize_amplitude(load_wav_mono(s.source_path, self.sr))
        win = int(self.dur * self.sr)
        chunk = preprocess_window(self._audio[s.source_path][s.start_sample:s.start_sample + win],
                                  self.sr, self.dur, dc_removal=self.dc_removal)
        log_mel, ratio = extract_features(chunk, self.mel_params)
        return (torch.from_numpy(log_mel).unsqueeze(0),
                torch.tensor([ratio], dtype=torch.float32), s.label)


def build_dataset(args, ckpt: dict):
    sr, dur, mel = ckpt["sample_rate"], ckpt["duration_sec"], ckpt["mel_params"]
    dc = ckpt.get("dc_removal", False)
    split_idx = ["train", "val", "test"].index(args.split)
    if args.no_cache:
        segs = build_segment_index(args.dataset_root, sr, dur, args.hop_sec)
        segs = split_by_source_file(segs, seed=args.seed)[split_idx]
        return _UncachedDataset(segs, sr, dur, mel, dc), segs
    cache, *rows = load_splits(args.dataset_root, sr, dur, args.hop_sec, mel, dc, seed=args.seed)
    ds = FootstepDataset(cache, rows[split_idx], sr=sr, mel_params=mel)
    return ds, [ds.segment(i) for i in range(len(ds))]


def evaluate(args) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model, ckpt = load_checkpoint(args.checkpoint, device)
    decision = ckpt.get("decision", {})
    p_thr = args.prob_threshold if args.prob_threshold is not None else \
        decision.get("prob_threshold", 0.5)
    r_thr = args.min_low_freq_ratio if args.min_low_freq_ratio is not None else \
        decision.get("min_low_freq_ratio", 0.0)

    ds, segments = build_dataset(args, ckpt)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    out = predict(model, loader, device)
    groups = [esc50_class_name(esc50_class(s.source_path)) for s in segments]

    results = {"checkpoint": args.checkpoint, "split": args.split}
    operating_points = [("argmax", 0.5, 0.0)]
    if (p_thr, r_thr) != (0.5, 0.0):
        operating_points.append(("deployed", p_thr, r_thr))
    for name, pt, rt in operating_points:
        preds = decide(out["prob"], out["ratio"], pt, rt)
        m = binary_metrics(out["label"], preds)
        m.update(prob_threshold=pt, min_low_freq_ratio=rt,
                 false_alarms_by_class=false_alarms_by_group(out["label"], preds, groups))
        results[name] = m

    # Per-window latency of the model alone at batch size 1 (what live inference does).
    x, aux, _ = ds[0]
    x, aux = x[None].to(device), aux[None].to(device)
    with torch.no_grad():
        for _ in range(10):
            model(x, aux)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            model(x, aux)
        if device.type == "cuda":
            torch.cuda.synchronize()
    results["inference_ms_per_window"] = (time.perf_counter() - t0) / 100 * 1000
    results["device"] = str(device)
    return results


def print_results(results: dict) -> None:
    split = results["split"].upper()
    for name in ("argmax", "deployed"):
        m: Optional[dict] = results.get(name)
        if m is None:
            continue
        title = (f"\n=== {split} SET RESULTS [{name}: p>={m['prob_threshold']:.2f}, "
                 f"low_freq_ratio>={m['min_low_freq_ratio']:.2f}] ===")
        print(format_metrics(m, title))
        print("False alarms per class:")
        print(format_false_alarms(m["false_alarms_by_class"]))
    print(f"\nModel inference time: {results['inference_ms_per_window']:.3f} ms/window "
          f"(batch 1, device={results['device']})")


def main() -> None:
    args = parse_args()
    results = evaluate(args)
    print_results(results)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
