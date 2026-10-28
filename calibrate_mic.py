"""
calibrate_mic.py

Measures a microphone in place: records 5 s of silence, then 5 s of you
walking near it, and reports
  - noise floor (50 ms RMS, median and 95th percentile) and DC offset
  - footstep level (95th percentile 50 ms RMS) and peak, and the margin
    over the noise floor
  - clipping, both at the mic/ADC and after --gain
  - a suggested --gain and --min_rms_dbfs (the detector's energy floor)
and prints the command line to use. Needs only numpy, sounddevice and
soxr, so it runs on the Pi as well as on the laptop.

Usage:
    python calibrate_mic.py --device_name "USB"
    python calibrate_mic.py --device_name "USB" --gain 4 --save_wav calib
"""

import argparse
import os
from typing import Iterator

import numpy as np

from realtime.detector import DEFAULT_MIN_RMS_DBFS, LEVEL_FRAME_SEC, add_audio_args, dbfs, \
    open_source

SR = 16000
TARGET_PEAK_DBFS = -6.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=5.0, help="length of each recording")
    p.add_argument("--countdown", type=float, default=3.0)
    p.add_argument("--save_wav", type=str, default=None,
                   help="folder to save silence.wav / walking.wav (16 kHz) for inspection")
    add_audio_args(p)
    return p.parse_args()


def take(blocks: Iterator[np.ndarray], seconds: float) -> np.ndarray:
    """Consume `seconds` of audio from the stream (audio clock, not wall clock)."""
    need, out = int(seconds * SR), []
    while need > 0:
        b = next(blocks)
        out.append(b[:need])
        need -= len(b)
    return np.concatenate(out)


def countdown(blocks: Iterator[np.ndarray], message: str, seconds: float) -> None:
    print(f"\n{message}")
    for k in range(int(round(seconds)), 0, -1):
        print(f"  {k}...", flush=True)
        take(blocks, 1.0)  # discard, but keep draining the stream
    print("  recording", flush=True)


def frame_levels(y: np.ndarray) -> np.ndarray:
    """50 ms RMS levels in dBFS, DC removed per frame (same as the detector)."""
    frame = int(LEVEL_FRAME_SEC * SR)
    f = y[:len(y) // frame * frame].reshape(-1, frame)
    f = f - f.mean(axis=1, keepdims=True)
    return 20 * np.log10(np.sqrt(np.mean(f * f, axis=1)) + 1e-10)


def main() -> None:
    args = parse_args()
    if args.list_devices:
        from realtime.audio_input import list_input_devices
        list_input_devices()
        return

    source = open_source(args, SR)
    print(f"Input: {source.description}, gain x{args.gain}")
    with source:
        blocks = source.blocks()
        take(blocks, 0.5)  # let the device settle
        stats = source.conditioner.stats
        countdown(blocks, f"Stay QUIET for {args.seconds:.0f} s (normal room noise is fine).",
                  args.countdown)
        stats.reset()
        silence = take(blocks, args.seconds)
        clip_sil = (stats.clipped_in, stats.clipped_out, stats.samples)
        countdown(blocks, f"Now WALK near the microphone for {args.seconds:.0f} s.",
                  args.countdown)
        stats.reset()
        walking = take(blocks, args.seconds)
        clip_in, clip_out, n = stats.clipped_in, stats.clipped_out, max(stats.samples, 1)
    source.monitor.maybe_report(force=True)

    if args.save_wav:
        import soundfile as sf
        os.makedirs(args.save_wav, exist_ok=True)
        sf.write(os.path.join(args.save_wav, "silence.wav"), silence, SR)
        sf.write(os.path.join(args.save_wav, "walking.wav"), walking, SR)

    sil, walk = frame_levels(silence), frame_levels(walking)
    noise_med, noise_p95 = float(np.median(sil)), float(np.percentile(sil, 95))
    step_level = float(np.percentile(walk, 95))
    step_peak = dbfs(float(np.max(np.abs(walking - walking.mean()))))
    margin = step_level - noise_p95
    dc = float(np.mean(silence))

    print("\n=== Microphone calibration (levels after --gain x%g) ===" % args.gain)
    print(f"Noise floor (50 ms RMS):  median {noise_med:6.1f} dBFS, 95th pct {noise_p95:6.1f} dBFS")
    print(f"DC offset:                {dc:+.4f} ({dbfs(abs(dc)):.1f} dBFS)")
    print(f"Footstep level (95th pct 50 ms RMS while walking): {step_level:6.1f} dBFS")
    print(f"Footstep peak:            {step_peak:6.1f} dBFS")
    print(f"Margin over noise floor:  {margin:5.1f} dB")
    print(f"Clipping while walking:   mic/ADC {100 * clip_in / n:.2f}% of samples, "
          f"after --gain {100 * clip_out / n:.2f}%  (silence: {clip_sil[0] + clip_sil[1]} samples)")

    # Gain: bring the footstep peak to TARGET_PEAK_DBFS, never past clipping.
    gain = args.gain * 10 ** ((TARGET_PEAK_DBFS - step_peak) / 20)
    if clip_in:
        print("\n! The mic clips BEFORE --gain: lower its input level in the OS mixer "
              "(Windows Sound settings / alsamixer); --gain cannot undo this.")
    gain = float(np.clip(gain, 0.1, 50.0))
    shift = 20 * np.log10(gain / args.gain)

    # Energy floor: comfortably above the noise and below footsteps; with a small
    # margin there is no room for both, so split it evenly.
    if margin <= 0:
        floor = DEFAULT_MIN_RMS_DBFS
    elif margin < 12.0:
        floor = noise_p95 + margin / 2
    else:
        floor = noise_p95 + max(6.0, margin / 3)
    print("\n=== Suggestion ===")
    if margin < 10:
        print(f"! Footsteps are only {margin:.1f} dB above the noise floor -- move the mic "
              "closer to the floor, or check that it is the right device.")
    if abs(dc) > 0.01:
        print("! Large DC offset: use a model trained with --dc_removal (the v3 models are).")
    print(f"--gain {gain:.2f}  (footstep peak -> {TARGET_PEAK_DBFS:.0f} dBFS; the model's features "
          "are scale-invariant, so gain only moves levels, the energy floor and clipping)")
    print(f"--min_rms_dbfs {floor + shift:.1f}  (energy floor at that gain; "
          f"noise p95 would be {noise_p95 + shift:.1f}, footsteps {step_level + shift:.1f} dBFS)")
    dev = f'--device_name "{args.device_name}" ' if args.device_name else \
        (f"--device_index {args.device_index} " if args.device_index is not None else "")
    host = f"--host_api {args.host_api} " if args.host_api else ""
    print(f"\nExample: python infer_vaaman.py --onnx model.onnx {dev}{host}"
          f"--gain {gain:.2f} --min_rms_dbfs {floor + shift:.1f}")


if __name__ == "__main__":
    main()
