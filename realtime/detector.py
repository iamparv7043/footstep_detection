"""
realtime/detector.py

Decision logic shared by infer_live.py (PyTorch) and infer_vaaman.py
(ONNX Runtime): ring buffer, energy floor, feature extraction, threshold
+ low-frequency gate, temporal smoothing, console output and timing.

The model backend is any callable `predict(log_mel, low_freq_ratio) ->
footstep probability`, so both scripts run exactly the same pipeline.
"""

import argparse
import json
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Iterable, Optional

import numpy as np

from preprocessing.audio import preprocess_buffer
from preprocessing.features import compute_low_freq_ratio, extract_features

Predictor = Callable[[np.ndarray, float], float]

# Used only if the model config carries no tuned thresholds (tune_thresholds.py).
FALLBACK_DECISION = {"prob_threshold": 0.5, "min_low_freq_ratio": 0.0}
DEFAULT_MIN_RMS_DBFS = -60.0
LEVEL_FRAME_SEC = 0.05


def dbfs(x: float) -> float:
    return 20.0 * np.log10(max(x, 1e-10))


def short_term_level(window: np.ndarray, sr: int) -> float:
    """Loudest 50 ms RMS in the window (DC removed), in dBFS. A footstep is a
    short thump, so the loudest frame tracks it far better than the 1 s RMS."""
    frame = max(1, int(LEVEL_FRAME_SEC * sr))
    n = len(window) // frame * frame
    frames = window[:n].reshape(-1, frame)
    frames = frames - frames.mean(axis=1, keepdims=True)
    return dbfs(float(np.sqrt(np.max(np.mean(frames * frames, axis=1)))))


class RingBuffer:
    """Fixed-size sample buffer without per-push allocation."""

    def __init__(self, size: int):
        self.size = size
        self.buf = np.zeros(size, dtype=np.float32)
        self.pos = 0          # next write position
        self.filled = 0

    def push(self, chunk: np.ndarray) -> None:
        n = len(chunk)
        if n >= self.size:
            self.buf[:] = chunk[-self.size:]
            self.pos, self.filled = 0, self.size
            return
        end = self.pos + n
        if end <= self.size:
            self.buf[self.pos:end] = chunk
        else:
            k = self.size - self.pos
            self.buf[self.pos:] = chunk[:k]
            self.buf[:n - k] = chunk[k:]
        self.pos = end % self.size
        self.filled = min(self.size, self.filled + n)

    def latest(self, out: Optional[np.ndarray] = None) -> np.ndarray:
        """The buffer in time order, written into `out` (one copy)."""
        out = np.empty(self.size, dtype=np.float32) if out is None else out
        k = self.size - self.pos
        out[:k] = self.buf[self.pos:]
        out[k:] = self.buf[:self.pos]
        return out


@dataclass
class DecisionConfig:
    prob_threshold: float
    min_low_freq_ratio: float
    min_rms_dbfs: float = DEFAULT_MIN_RMS_DBFS
    smoothing_window: int = 3
    smoothing_min_hits: int = 2


@dataclass
class WindowResult:
    level_dbfs: float
    peak_dbfs: float
    low_freq_ratio: float
    prob: Optional[float]     # None when the window was below the energy floor
    hit: bool                 # this window alone passes threshold + gate
    is_footstep: bool         # after temporal smoothing
    compute_ms: float


class FootstepDetector:
    """Energy floor -> features -> model -> threshold/gate -> smoothing."""

    def __init__(self, predict: Predictor, sr: int, duration_sec: float, mel_params: dict,
                 dc_removal: bool, decision: DecisionConfig):
        self.predict, self.sr, self.duration_sec = predict, sr, duration_sec
        self.mel_params, self.dc_removal, self.cfg = mel_params, dc_removal, decision
        self.recent = deque(maxlen=decision.smoothing_window)

    def warm_up(self) -> None:
        """Run the full path once so the first live window isn't delayed by
        lazy imports / ONNX Runtime initialisation."""
        window = np.zeros(int(self.duration_sec * self.sr), dtype=np.float32)
        log_mel, ratio = extract_features(preprocess_buffer(window, self.sr, self.duration_sec,
                                                            self.dc_removal), self.mel_params)
        self.predict(log_mel, ratio)

    def process(self, window: np.ndarray) -> WindowResult:
        t0 = time.perf_counter()
        level = short_term_level(window, self.sr)
        peak = dbfs(float(np.max(np.abs(window))))
        processed = preprocess_buffer(window, sr=self.sr, duration_sec=self.duration_sec,
                                      dc_removal=self.dc_removal)
        if level < self.cfg.min_rms_dbfs:
            # Too quiet to be a footstep: peak normalisation would blow the
            # noise floor up to full scale, so don't ask the model at all.
            ratio, prob, hit = compute_low_freq_ratio(processed, self.sr), None, False
        else:
            log_mel, ratio = extract_features(processed, self.mel_params)
            prob = float(self.predict(log_mel, ratio))
            hit = prob >= self.cfg.prob_threshold and ratio >= self.cfg.min_low_freq_ratio
        self.recent.append(hit)
        is_footstep = (len(self.recent) == self.cfg.smoothing_window and
                       sum(self.recent) >= self.cfg.smoothing_min_hits)
        return WindowResult(level, peak, ratio, prob, hit, is_footstep,
                            (time.perf_counter() - t0) * 1000)


def run_loop(blocks: Iterable[np.ndarray], detector: FootstepDetector, interval_sec: float,
             debug: bool = False, on_result: Optional[Callable[[WindowResult], None]] = None,
             quiet: bool = False, max_sec: Optional[float] = None) -> list:
    """Push audio into the ring buffer and run the detector every `interval_sec`
    of *audio* (sample-clock driven, so a slow loop never double-counts time).
    Returns the per-window compute times in ms."""
    sr = detector.sr
    ring = RingBuffer(int(detector.duration_sec * sr))
    window = np.empty(ring.size, dtype=np.float32)
    hop = max(1, int(interval_sec * sr))
    since_last, total, times = 0, 0, []
    try:
        for chunk in blocks:
            ring.push(chunk)
            since_last += len(chunk)
            total += len(chunk)
            if max_sec is not None and total >= max_sec * sr:
                break
            if since_last < hop or ring.filled < ring.size:
                continue
            since_last = 0
            r = detector.process(ring.latest(window))
            times.append(r.compute_ms)
            if on_result is not None:
                on_result(r)
            if not quiet:
                print_result(r, debug)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    if times:
        print(f"Processed {len(times)} windows: features+model {np.mean(times):.2f} ms/window "
              f"(median {np.median(times):.2f}, max {np.max(times):.2f})", file=sys.stderr)
    return times


def print_result(r: WindowResult, debug: bool) -> None:
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    label = "FOOTSTEP DETECTED" if r.is_footstep else "NO FOOTSTEP"
    if r.prob is None:
        conf = "  quiet"
    else:
        conf = f"{100 * (r.prob if r.is_footstep else 1 - r.prob):5.1f}%"
    line = f"[{ts}] {label:17s} | confidence={conf} | low_freq_ratio={r.low_freq_ratio:.2f}"
    if debug:
        p = "  -  " if r.prob is None else f"{r.prob:.3f}"
        line += (f" | rms={r.level_dbfs:6.1f} dBFS peak={r.peak_dbfs:6.1f} dBFS p={p}"
                 f" hit={int(r.hit)} {r.compute_ms:.1f}ms")
    print(line, flush=True)


def add_common_args(p: argparse.ArgumentParser) -> None:
    """Command-line options shared by infer_live.py and infer_vaaman.py."""
    add_decision_args(p)
    add_audio_args(p)
    p.add_argument("--max_sec", type=float, default=None,
                   help="stop after this many seconds of audio (default: run until Ctrl+C)")
    p.add_argument("--debug", action="store_true",
                   help="print RMS, peak, low-freq ratio, probability and timing per window")


def add_decision_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("decision (defaults come from the model config)")
    g.add_argument("--prob_threshold", type=float, default=None)
    g.add_argument("--min_low_freq_ratio", type=float, default=None,
                   help="reject a footstep if the low-frequency energy ratio is below this")
    g.add_argument("--min_rms_dbfs", type=float, default=None,
                   help=f"energy floor: windows whose loudest 50 ms RMS is below this are "
                        f"NO FOOTSTEP without running the model (default "
                        f"{DEFAULT_MIN_RMS_DBFS}; see calibrate_mic.py)")
    g.add_argument("--smoothing_window", type=int, default=3)
    g.add_argument("--smoothing_min_hits", type=int, default=2)
    g.add_argument("--infer_interval_sec", type=float, default=0.3)


def add_audio_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("audio input")
    g.add_argument("--list_devices", action="store_true",
                   help="list input devices (host API, channels, default rate) and exit")
    g.add_argument("--device_index", type=int, default=None)
    g.add_argument("--device_name", type=str, default=None,
                   help="substring of the device name; matches are ranked by host API")
    g.add_argument("--host_api", type=str, default=None,
                   help="restrict to a host API, e.g. WASAPI, DirectSound, MME, ALSA")
    g.add_argument("--gain", type=float, default=1.0, help="linear input gain")
    g.add_argument("--input_block_sec", type=float, default=0.05)
    g.add_argument("--latency", choices=["low", "high"], default="high")
    g.add_argument("--input_wav", type=str, default=None,
                   help="run on a WAV file instead of a microphone (testing)")
    g.add_argument("--realtime", action="store_true",
                   help="with --input_wav: play the file at real-time speed")


def decision_from_args(args: argparse.Namespace, cfg: dict) -> DecisionConfig:
    """CLI values override the tuned thresholds stored in the model config."""
    tuned = cfg.get("decision") or {}
    if not tuned and (args.prob_threshold is None or args.min_low_freq_ratio is None):
        print("NOTE: model config has no tuned thresholds (run tune_thresholds.py); using "
              f"{FALLBACK_DECISION}", file=sys.stderr)
    pick = lambda name, default: getattr(args, name) if getattr(args, name) is not None \
        else tuned.get(name, default)
    return DecisionConfig(
        prob_threshold=pick("prob_threshold", FALLBACK_DECISION["prob_threshold"]),
        min_low_freq_ratio=pick("min_low_freq_ratio", FALLBACK_DECISION["min_low_freq_ratio"]),
        min_rms_dbfs=pick("min_rms_dbfs", DEFAULT_MIN_RMS_DBFS),
        smoothing_window=args.smoothing_window, smoothing_min_hits=args.smoothing_min_hits)


def open_source(args: argparse.Namespace, sr: int):
    """MicrophoneSource or WavFileSource from the common CLI options."""
    from realtime.audio_input import MicrophoneSource, WavFileSource
    if args.input_wav:
        return WavFileSource(args.input_wav, sr, args.input_block_sec, args.gain, args.realtime)
    return MicrophoneSource(sr, args.device_index, args.device_name, args.host_api,
                            args.input_block_sec, args.gain, args.latency)


def load_json(path: str) -> dict:
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def run_detector(args: argparse.Namespace, predict: Predictor, cfg: dict) -> None:
    """Common main body: open the input, print the setup, run the loop."""
    sr, duration_sec, mel_params = cfg["sample_rate"], cfg["duration_sec"], cfg["mel_params"]
    dc_removal = cfg.get("dc_removal", False)
    decision = decision_from_args(args, cfg)
    detector = FootstepDetector(predict, sr, duration_sec, mel_params, dc_removal, decision)
    detector.warm_up()
    source = open_source(args, sr)
    print(f"Input: {source.description} -> mono {sr} Hz float32"
          + (f", gain x{args.gain}" if args.gain != 1.0 else ""))
    print(f"Decision: p>={decision.prob_threshold:.2f}, low_freq_ratio>="
          f"{decision.min_low_freq_ratio:.2f}, energy floor {decision.min_rms_dbfs:.1f} dBFS, "
          f"smoothing {decision.smoothing_min_hits}/{decision.smoothing_window}, "
          f"dc_removal={dc_removal}")
    print("\nListening for footsteps... (Ctrl+C to stop)\n")
    with source:
        run_loop(source.blocks(), detector, args.infer_interval_sec, debug=args.debug,
                 max_sec=args.max_sec)
    source.monitor.maybe_report(source.conditioner.stats, force=True)
