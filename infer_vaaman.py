"""
infer_vaaman.py

Real-time footstep detection on a Raspberry Pi / Vicharak Vaaman (or any
Linux/ARM board) with ONNX Runtime only -- no PyTorch on the board.
Shares all audio input, preprocessing and decision logic with
infer_live.py (see realtime/).

Setup on the board (once):
    python3 -m venv venv
    source venv/bin/activate
    sudo apt install libportaudio2
    pip install -r requirements-pi.txt

Files needed on the board (copied from the laptop via scp):
    infer_vaaman.py, calibrate_mic.py, bench_pi.py
    realtime/        (__init__.py, audio_input.py, detector.py, backends.py)
    preprocessing/   (__init__.py, audio.py, features.py)
    model.onnx + model_config.json   (from export_onnx.py)

Usage:
    python3 infer_vaaman.py --list_devices
    python3 infer_vaaman.py --onnx model.onnx --config model_config.json --device_name "USB"
    python3 infer_vaaman.py --onnx model.onnx --device_name "USB" --debug
"""

import argparse

from realtime.detector import add_common_args, run_detector


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", type=str, default="model.onnx")
    p.add_argument("--config", type=str, default=None,
                   help="model_config.json (default: next to the .onnx file)")
    p.add_argument("--threads", type=int, default=None,
                   help="ONNX Runtime intra-op threads (default: min(2, CPU cores))")
    add_common_args(p)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_devices:
        from realtime.audio_input import list_input_devices
        list_input_devices()
        return

    from realtime.backends import load_onnx_with_config
    print(f"Loading ONNX model from {args.onnx} ...")
    predictor, cfg = load_onnx_with_config(args.onnx, args.config, args.threads)
    print(f"Loaded. sample_rate={cfg['sample_rate']}, duration_sec={cfg['duration_sec']}, "
          f"use_aux_features={cfg.get('use_aux_features', False)}, "
          f"ONNX inputs: {predictor.input_names}")
    run_detector(args, predictor, cfg)


if __name__ == "__main__":
    main()
