"""
train.py

Trains FootstepCNN from scratch and writes a full diagnostic report into
--out_dir (never into checkpoints/ itself, so the deployed baseline
model is not overwritten):
  best_model.pt          self-contained checkpoint (preprocessing + arch)
  loss_curve.png         loss vs epoch
  accuracy_curve.png     accuracy vs epoch
  history.json           per-epoch metrics and timings
  metrics.json           validation (and with --eval_test, test) metrics
  training_report.txt    epochs, GPU, params, loss, dropout, batch size,
                         timings, metrics

Features are cached once per window (dataset.build_feature_cache) and
augmented on the fly; training uses mixed precision on CUDA. Every run
is seeded (--seed) and reproducible for a given --num_workers.

Usage:
    python train.py --out_dir checkpoints/v3/baseline
    python train.py --out_dir checkpoints/v3/ls --dc_removal --label_smoothing 0.1
"""

import argparse
import copy
import json
import os
import platform
import random
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset import (
    AugmentConfig, FootstepDataset, LABEL_NAMES, esc50_class, load_splits, seed_worker,
)
from metrics import binary_metrics, format_metrics, predict
from models.cnn import FootstepCNN

PROTECTED = {os.path.normcase(os.path.abspath(p)) for p in
             ("checkpoints/best_model.pt", "checkpoints/model.onnx", "checkpoints/model_config.json")}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset_root", type=str, default="dataset")
    p.add_argument("--out_dir", type=str, default="checkpoints/v3/run",
                   help="run folder; best_model.pt, plots and reports go here")
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--duration_sec", type=float, default=1.0)
    p.add_argument("--hop_sec", type=float, default=0.5)
    p.add_argument("--n_fft", type=int, default=1024)
    p.add_argument("--hop_length", type=int, default=320)
    p.add_argument("--win_length", type=int, default=1024)
    p.add_argument("--n_mels", type=int, default=64)
    p.add_argument("--dc_removal", action="store_true",
                   help="subtract the mean of every window (stored in the checkpoint, "
                        "applied identically at inference)")
    p.add_argument("--no_aux", action="store_true",
                   help="train without the low-frequency-ratio aux input (ablation)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=2,
                   help="DataLoader worker processes (0 = main process)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--scheduler", choices=["plateau", "cosine", "none"], default="plateau")
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--mixup_alpha", type=float, default=0.0,
                   help="mixup Beta(alpha, alpha) on log-mel + aux; 0 = off")
    p.add_argument("--mix_prob", type=float, default=0.0,
                   help="probability of mixing a training negative (ESC-50) under a footstep")
    p.add_argument("--mix_snr_db", type=float, nargs=2, default=(0.0, 20.0))
    p.add_argument("--oversample", type=str, default="",
                   help="oversample ESC-50 classes in training, e.g. '22:3,30:2' "
                        "(class id:factor)")
    p.add_argument("--n_freq_masks", type=int, default=1)
    p.add_argument("--n_time_masks", type=int, default=1)
    p.add_argument("--freq_mask_width", type=int, default=8)
    p.add_argument("--time_mask_width", type=int, default=8)
    p.add_argument("--no_amp", action="store_true", help="disable mixed precision on CUDA")
    p.add_argument("--eval_test", action="store_true",
                   help="also evaluate on the test split at the end (leave off while "
                        "comparing experiments, which must use validation only)")
    p.add_argument("--seed", type=int, default=42,
                   help="seed for the data split (keep at 42 to compare runs)")
    p.add_argument("--train_seed", type=int, default=0,
                   help="seed for weights, sampling and augmentation")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_oversample(spec: str) -> Dict[int, float]:
    out = {}
    for part in filter(None, (s.strip() for s in spec.split(","))):
        cls, factor = part.split(":")
        out[int(cls)] = float(factor)
    return out


def make_loaders(args, mel_params: dict):
    cache, train_rows, val_rows, test_rows = load_splits(
        args.dataset_root, args.sr, args.duration_sec, args.hop_sec, mel_params,
        args.dc_removal, seed=args.seed)
    seg = cache.segments
    counts = lambda rows: {c: sum(seg[i].label == c for i in rows) for c in (0, 1)}
    print(f"Total segments: {len(seg)}")
    print(f"  Train: {len(train_rows)}  {counts(train_rows)}")
    print(f"  Val:   {len(val_rows)}  {counts(val_rows)}")
    print(f"  Test:  {len(test_rows)}  {counts(test_rows)}")

    aug = AugmentConfig(n_freq_masks=args.n_freq_masks, n_time_masks=args.n_time_masks,
                        freq_mask_width=args.freq_mask_width,
                        time_mask_width=args.time_mask_width,
                        mix_prob=args.mix_prob, mix_snr_db=tuple(args.mix_snr_db))
    train_negatives = [i for i in train_rows if seg[i].label == 0]
    train_ds = FootstepDataset(cache, train_rows, sr=args.sr, mel_params=mel_params,
                               augment=True, aug=aug, background=train_negatives,
                               seed=args.train_seed)
    val_ds = FootstepDataset(cache, val_rows, sr=args.sr, mel_params=mel_params)
    test_ds = FootstepDataset(cache, test_rows, sr=args.sr, mel_params=mel_params)

    gen = torch.Generator().manual_seed(args.train_seed)
    sampler = None
    factors = parse_oversample(args.oversample)
    if factors:
        weights = [factors.get(esc50_class(seg[i].source_path), 1.0) if seg[i].label == 0
                   else 1.0 for i in train_rows]
        sampler = WeightedRandomSampler(weights, num_samples=len(train_rows),
                                        replacement=True, generator=gen)
        print(f"Oversampling ESC-50 classes {factors}")

    loader_kwargs = dict(num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
                         persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None,
                              sampler=sampler, generator=gen, **loader_kwargs)
    eval_kwargs = dict(batch_size=256, num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, **eval_kwargs)
    test_loader = DataLoader(test_ds, **eval_kwargs)
    return train_loader, val_loader, test_loader, counts(train_rows)


def compute_class_weights(counts: dict, device: torch.device) -> torch.Tensor:
    total = counts[0] + counts[1]
    w0 = total / (2.0 * max(counts[0], 1))
    w1 = total / (2.0 * max(counts[1], 1))
    return torch.tensor([w0, w1], dtype=torch.float32, device=device)


def train_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
                device: torch.device, amp: bool, mixup_alpha: float,
                rng: np.random.Generator) -> Dict[str, float]:
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    tp = fp = fn = 0
    for x, aux, y in loader:
        x = x.to(device, non_blocking=True)
        aux = aux.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            if mixup_alpha > 0:
                lam = float(rng.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[perm]
                aux = lam * aux + (1 - lam) * aux[perm]
                logits = model(x, aux)
                loss = lam * criterion(logits, y) + (1 - lam) * criterion(logits, y[perm])
            else:
                logits = model(x, aux)
                loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        preds = logits.argmax(dim=1)
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
        correct += (preds == y).sum().item()
        tp += ((preds == 1) & (y == 1)).sum().item()
        fp += ((preds == 1) & (y == 0)).sum().item()
        fn += ((preds == 0) & (y == 1)).sum().item()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return dict(loss=total_loss / max(n, 1), accuracy=correct / max(n, 1), f1=f1)


def evaluate_split(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                   device: torch.device) -> Dict[str, object]:
    out = predict(model, loader, device)
    probs = torch.from_numpy(np.stack([1 - out["prob"], out["prob"]], axis=1)).clamp_min(1e-7)
    labels = torch.from_numpy(out["label"])
    w = criterion.weight.cpu() if criterion.weight is not None else None
    loss = nn.functional.nll_loss(probs.log(), labels, weight=w).item()
    m = binary_metrics(out["label"], (out["prob"] >= 0.5).astype(np.int64))
    m["loss"] = loss
    return m


def measure_inference_time(model: nn.Module, loader: DataLoader, device: torch.device,
                           n_batches: int = 20) -> float:
    """Average per-sample inference time in milliseconds, CPU or GPU."""
    model.eval()
    times = []
    with torch.no_grad():
        for i, (x, aux, _) in enumerate(loader):
            if i >= n_batches:
                break
            x, aux = x.to(device), aux.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x, aux)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) / x.size(0))
    return float(np.mean(times)) * 1000 if times else float("nan")


def get_gpu_info(device: torch.device) -> str:
    if device.type == "cuda":
        return f"{torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})"
    return f"CPU ({platform.processor() or platform.machine()})"


def save_plots(history: dict, best_epoch: int, out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")  # no display needed, just save PNGs
    import matplotlib.pyplot as plt  # imported here so DataLoader workers skip it
    epochs_x = list(range(1, len(history["train_loss"]) + 1))
    for key, ylabel, fname in (("loss", "Loss", "loss_curve.png"),
                               ("acc", "Accuracy", "accuracy_curve.png")):
        plt.figure(figsize=(7, 5))
        plt.plot(epochs_x, history[f"train_{key}"], label=f"Train {ylabel}")
        plt.plot(epochs_x, history[f"val_{key}"], label=f"Val {ylabel}")
        plt.axvline(best_epoch, color="gray", linestyle="--", alpha=0.5,
                    label=f"Best epoch ({best_epoch})")
        plt.xlabel("Epoch"); plt.ylabel(ylabel); plt.title(f"{ylabel} vs Epoch")
        plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=150)
        plt.close()


def main() -> None:
    args = parse_args()
    ckpt_path = os.path.join(args.out_dir, "best_model.pt")
    if os.path.normcase(os.path.abspath(ckpt_path)) in PROTECTED:
        raise SystemExit(f"Refusing to overwrite {ckpt_path}; choose another --out_dir.")
    os.makedirs(args.out_dir, exist_ok=True)

    set_seed(args.train_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    print(f"Using device: {device} -- {get_gpu_info(device)} | AMP={amp}")

    mel_params = dict(sample_rate=args.sr, n_fft=args.n_fft, hop_length=args.hop_length,
                      win_length=args.win_length, n_mels=args.n_mels)
    train_loader, val_loader, test_loader, train_counts = make_loaders(args, mel_params)

    use_aux = not args.no_aux
    model = FootstepCNN(n_mels=args.n_mels, dropout=args.dropout,
                        use_aux_features=use_aux).to(device)
    param_breakdown = model.param_breakdown()
    total_params = model.count_params()
    print(f"Model parameters: {total_params:,}  (aux input: {use_aux})")

    class_weights = compute_class_weights(train_counts, device)
    print(f"Class weights (no_footstep, footstep): {class_weights.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                               factor=0.5, patience=3)
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = None
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    mix_rng = np.random.default_rng(args.train_seed + 1)

    history = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc", "train_f1",
                               "val_f1", "val_precision", "val_recall", "epoch_sec", "lr")}
    best_f1, best_state, best_epoch, best_val = -1.0, None, 0, None
    epochs_without_improve = 0
    t_train = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = train_epoch(model, train_loader, criterion, optimizer, scaler, device, amp,
                         args.mixup_alpha, mix_rng)
        t_epoch = time.time() - t0
        va = evaluate_split(model, val_loader, criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(va["f1"])
        elif scheduler is not None:
            scheduler.step()

        for k, v in (("train_loss", tr["loss"]), ("val_loss", va["loss"]),
                     ("train_acc", tr["accuracy"]), ("val_acc", va["accuracy"]),
                     ("train_f1", tr["f1"]), ("val_f1", va["f1"]),
                     ("val_precision", va["precision"]), ("val_recall", va["recall"]),
                     ("epoch_sec", t_epoch), ("lr", lr)):
            history[k].append(v)
        print(f"Epoch {epoch:02d}/{args.epochs} (train {t_epoch:.1f}s) | "
              f"train_loss={tr['loss']:.4f} acc={tr['accuracy']:.3f} f1={tr['f1']:.3f} | "
              f"val_loss={va['loss']:.4f} acc={va['accuracy']:.3f} P={va['precision']:.3f} "
              f"R={va['recall']:.3f} F1={va['f1']:.3f}")

        if va["f1"] > best_f1:
            best_f1, best_epoch, best_val = va["f1"], epoch, va
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} "
                      f"(no val F1 improvement for {args.patience} epochs).")
                break
    train_minutes = (time.time() - t_train) / 60
    epochs_run = len(history["train_loss"])
    model.load_state_dict(best_state)

    test = evaluate_split(model, test_loader, criterion, device) if args.eval_test else None
    inference_ms = measure_inference_time(model, val_loader, device)
    save_plots(history, best_epoch, args.out_dir)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_arch": {"n_mels": args.n_mels, "use_aux_features": use_aux,
                       "dropout": args.dropout},
        "class_names": LABEL_NAMES,
        "sample_rate": args.sr,
        "duration_sec": args.duration_sec,
        "mel_params": mel_params,
        "dc_removal": args.dc_removal,
        "best_val_f1": best_f1,
        "train_args": vars(args),
    }
    torch.save(checkpoint, ckpt_path)

    steady = history["epoch_sec"][1:] or history["epoch_sec"]
    metrics = {"best_epoch": best_epoch, "epochs_run": epochs_run, "val": best_val,
               "test": test, "epoch_sec_first": history["epoch_sec"][0],
               "epoch_sec_steady": float(np.mean(steady)), "train_minutes": train_minutes,
               "args": vars(args)}
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    test_line = (f"acc={test['accuracy']:.4f} precision={test['precision']:.4f} "
                 f"recall={test['recall']:.4f} f1={test['f1']:.4f}" if test else
                 "not run (use evaluate.py, or --eval_test)")
    report_lines = [
        "=" * 60,
        "TRAINING REPORT",
        "=" * 60,
        f"1. Epochs trained: {epochs_run} / {args.epochs} max (best model from epoch {best_epoch})",
        f"2. Device / GPU: {get_gpu_info(device)}  (mixed precision: {amp})",
        f"3. Total parameters: {total_params:,}",
        f"   Parameter breakdown by layer type: {param_breakdown}",
        f"4. Loss function: {criterion.__class__.__name__} (class-weighted: "
        f"{class_weights.tolist()}, label_smoothing={args.label_smoothing})",
        f"5. Dropout rate: {args.dropout}",
        f"6. Batch size: {args.batch_size}",
        f"7. Average inference time: {inference_ms:.3f} ms/sample",
        f"8. Optimizer: AdamW (lr={args.lr}, weight_decay={args.weight_decay}), "
        f"scheduler={args.scheduler}",
        f"9. Final test metrics: {test_line}",
        f"10. Best validation F1: {best_f1:.4f}",
        f"11. Time per epoch: {history['epoch_sec'][0]:.1f}s first, "
        f"{np.mean(steady):.1f}s steady; total {train_minutes:.1f} min",
        f"12. Preprocessing: dc_removal={args.dc_removal}, aux input={use_aux}; "
        f"augmentation: mixup={args.mixup_alpha}, mix_prob={args.mix_prob}, "
        f"oversample='{args.oversample}', specaugment={args.n_freq_masks}f/{args.n_time_masks}t",
        "",
        f"Plots saved to: {args.out_dir}/loss_curve.png, {args.out_dir}/accuracy_curve.png",
        "=" * 60,
    ]
    report_text = "\n".join(report_lines)
    with open(os.path.join(args.out_dir, "training_report.txt"), "w") as f:
        f.write(report_text + "\n")

    print("\n" + format_metrics(best_val, "Best VALIDATION metrics (threshold 0.5):"))
    if test:
        print("\n" + format_metrics(test, "TEST metrics (threshold 0.5):"))
    print("\n" + report_text)
    print(f"\nSaved best model (val F1={best_f1:.3f}) to {ckpt_path}")


if __name__ == "__main__":
    main()
