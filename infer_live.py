"""
infer_live.py

Real-time footstep detection from a microphone on the laptop, using a
PyTorch checkpoint. Shares all audio input, preprocessing and decision
logic with infer_vaaman.py (see realtime/); only the model backend
differs.

Thresholds default to the tuned values stored in the checkpoint by
tune_thresholds.py; command-line flags override them.

Usage:
    python infer_live.py --list_devices
    python infer_live.py --checkpoint checkpoints/v3/final/best_model.pt --device_name "USB"
    python infer_live.py --checkpoint checkpoints/v3/final/best_model.pt --device_name "USB" --debug
    python infer_live.py --checkpoint checkpoints/v3/final/best_model.pt --input_wav test.wav --debug
"""

import argparse

from realtime.detector import add_common_args, run_detector


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=str, default="checkpoints/v3/final/best_model.pt")
    p.add_argument("--torch_device", type=str, default="cpu",
                   help="cpu or cuda; at batch size 1 the CPU is usually as fast")
    add_common_args(p)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_devices:
        from realtime.audio_input import list_input_devices
        list_input_devices()
        return

    from realtime.backends import TorchPredictor
    print(f"Loading model from {args.checkpoint} ...")
    predictor = TorchPredictor(args.checkpoint, args.torch_device)
    cfg = predictor.config()
    print(f"Loaded. sample_rate={cfg['sample_rate']}, duration_sec={cfg['duration_sec']}, "
          f"use_aux_features={cfg['use_aux_features']}")
    run_detector(args, predictor, cfg)


if __name__ == "__main__":
    main()
