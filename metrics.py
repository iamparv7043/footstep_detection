"""
metrics.py

Shared prediction and metric helpers for train.py, evaluate.py and
tune_thresholds.py.
"""

from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch


@torch.no_grad()
def predict(model: torch.nn.Module, loader, device: torch.device) -> Dict[str, np.ndarray]:
    """Footstep probability, low-freq ratio and label for every sample, in loader order."""
    model.eval()
    probs, ratios, labels = [], [], []
    for x, aux, y in loader:
        x, aux = x.to(device, non_blocking=True), aux.to(device, non_blocking=True)
        logits = model(x, aux if model.use_aux_features else None)
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
        ratios.append(aux[:, 0].cpu())
        labels.append(y)
    return dict(prob=torch.cat(probs).numpy(), ratio=torch.cat(ratios).numpy(),
                label=torch.cat(labels).numpy())


def decide(prob: np.ndarray, ratio: np.ndarray, prob_threshold: float = 0.5,
           min_low_freq_ratio: float = 0.0) -> np.ndarray:
    """Per-window decision rule shared with the live detectors."""
    return ((prob >= prob_threshold) & (ratio >= min_low_freq_ratio)).astype(np.int64)


def binary_metrics(labels: np.ndarray, preds: np.ndarray) -> Dict[str, object]:
    """Accuracy / precision / recall / F1 for the footstep class, plus the
    confusion matrix [[TN, FP], [FN, TP]] (same as sklearn, without the import
    cost in every DataLoader worker)."""
    labels, preds = np.asarray(labels), np.asarray(preds)
    tp = int(np.sum((labels == 1) & (preds == 1)))
    fp = int(np.sum((labels == 0) & (preds == 1)))
    fn = int(np.sum((labels == 1) & (preds == 0)))
    tn = int(np.sum((labels == 0) & (preds == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(accuracy=(tp + tn) / max(len(labels), 1), precision=precision, recall=recall,
                f1=f1, confusion_matrix=[[tn, fp], [fn, tp]])


def false_alarms_by_group(labels: np.ndarray, preds: np.ndarray,
                          groups: Sequence[str]) -> List[dict]:
    """False alarms among negatives, grouped (e.g. by ESC-50 class), worst first."""
    totals, fas = Counter(), Counter()
    for y, p, g in zip(labels, preds, groups):
        if y == 0:
            totals[g] += 1
            fas[g] += int(p == 1)
    rows = [dict(group=g, false_alarms=fas[g], windows=n, rate=fas[g] / n)
            for g, n in totals.items()]
    return sorted(rows, key=lambda r: (-r["false_alarms"], r["group"]))


def format_metrics(m: dict, title: Optional[str] = None) -> str:
    cm = m["confusion_matrix"]
    lines = [title] if title else []
    lines += [
        f"Accuracy:  {m['accuracy']:.4f}",
        f"Precision: {m['precision']:.4f}",
        f"Recall:    {m['recall']:.4f}",
        f"F1-score:  {m['f1']:.4f}",
        "Confusion matrix (rows=true, cols=pred) [no_footstep, footstep]:",
        f"  true_no_footstep {cm[0][0]:>6d} {cm[0][1]:>6d}",
        f"  true_footstep    {cm[1][0]:>6d} {cm[1][1]:>6d}",
    ]
    return "\n".join(lines)


def format_false_alarms(rows: List[dict]) -> str:
    lines = [f"  {'class':22s} {'FA':>4s} / {'windows':>7s}  rate"]
    lines += [f"  {r['group']:22s} {r['false_alarms']:>4d} / {r['windows']:>7d}  {r['rate']:.3f}"
              for r in rows]
    return "\n".join(lines)
