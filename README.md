# Real-Time Footstep Detection (Edge-Deployable)

A CNN-based binary audio classifier that detects human footsteps from
live microphone audio in real time, built for edge deployment
(Raspberry Pi / Vicharak Vaaman with ONNX Runtime only).

## Features

- **Log-Mel spectrogram + CNN** (footstep vs. no_footstep) on 1 s windows,
  4-block CNN (~430K params) with BatchNorm, Dropout2d, Global Average Pooling
- **Low-frequency energy ratio** as an auxiliary input and as a tunable
  gate at inference time
- **File-level train/val/test split** (no window of a recording in two splits)
- **Fast, reproducible training**: per-window feature cache with on-the-fly
  augmentation, mixed precision, fixed seeds
- **Thresholds tuned on validation** (best F1 with recall >= 0.97), stored in
  the model config and used as defaults by the live detectors
- **Per-class false-alarm report** for the ESC-50 negatives
- **Robust microphone input** shared by laptop and Pi: host-API-aware device
  selection, real format probing with fallback, downmix of all channels,
  streaming resampling, energy floor, DC removal, gain, clipping warnings,
  rate-limited status messages, `--debug`, and a calibration helper
- **ONNX export** with a deployment config, so the Pi needs no PyTorch

## Project structure

```
footstep_detection/
├── dataset/                 footstep/*.wav, no_footstep/*.wav (ESC-50 names)
├── preprocessing/
│   ├── audio.py             load, mono, resample, DC removal, normalise, windowing
│   └── features.py          Log-Mel (cached filterbank), low-freq ratio, SpecAugment
├── models/cnn.py            CNN + load_checkpoint
├── realtime/                shared live pipeline (laptop + Pi, no torch needed)
│   ├── audio_input.py       device selection, probing, conditioning, resampling
│   ├── detector.py          ring buffer, energy floor, decision, smoothing, CLI
│   └── backends.py          ONNX Runtime and PyTorch predictors
├── dataset.py               split, feature cache, on-the-fly augmentation
├── metrics.py               shared metrics / per-class false alarms
├── train.py                 training + report (writes to checkpoints/v3/<run>)
├── experiments.py           one-change-at-a-time comparison on validation
├── tune_thresholds.py       threshold + gate sweep on validation
├── evaluate.py              test metrics, confusion matrix, per-class FAs
├── export_onnx.py           ONNX + model_config.json
├── infer_live.py            live detection on the laptop (.pt checkpoint)
├── infer_vaaman.py          live detection on the Pi (ONNX Runtime only)
├── calibrate_mic.py         measure a mic, suggest --gain / --min_rms_dbfs
├── requirements.txt         laptop
└── requirements-pi.txt      Pi
```

## Setup

Laptop (Windows, PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Pi:
```bash
sudo apt install libportaudio2 libsndfile1
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-pi.txt
```
(`pyserial` is listed for the planned XIAO serial input, which is not implemented yet.)

## Train, tune, evaluate, export

```powershell
python train.py --out_dir checkpoints/v3/final --dc_removal --eval_test
python tune_thresholds.py --checkpoint checkpoints/v3/final/best_model.pt
python evaluate.py --checkpoint checkpoints/v3/final/best_model.pt
python export_onnx.py --checkpoint checkpoints/v3/final/best_model.pt
```

`train.py` never writes into `checkpoints/` itself; each run gets its own
folder with `best_model.pt`, `loss_curve.png`, `accuracy_curve.png`,
`history.json`, `metrics.json` and `training_report.txt`.
The first run builds a feature cache in `.cache/features/` (about a minute);
later runs reuse it.

Useful `train.py` flags:
```
--dc_removal          subtract the window mean (stored in the model; applied at inference)
--no_aux              ablation without the low-frequency-ratio input
--label_smoothing F   --scheduler {plateau,cosine,none}   --mixup_alpha A
--mix_prob P          mix ESC-50 negatives under footsteps (SNR --mix_snr_db LO HI)
--oversample "28:3"   oversample ESC-50 classes (class id:factor)
--n_freq_masks N --n_time_masks N   SpecAugment
--train_seed S        weights/augmentation seed (runs are reproducible)
--num_workers N       DataLoader workers (default 2)
--eval_test           also report the test split (leave off while comparing)
```

`tune_thresholds.py` sweeps the probability threshold and the low-freq gate
on the validation split and stores the best pair (F1 under recall >= 0.97)
in the checkpoint and its `model_config.json`. `evaluate.py` then reports
both the raw argmax and the tuned operating point on the test split,
including false alarms per ESC-50 class (`--split val`, `--json out.json`).

`experiments.py` reproduces the comparison table in
`results/experiments_val.md` (validation only).

## Live inference

```powershell
python infer_live.py --list_devices
python calibrate_mic.py --device_name "USB"
python infer_live.py --checkpoint checkpoints/v3/final/best_model.pt --device_name "USB" --debug
```
On the Pi:
```bash
python3 infer_vaaman.py --list_devices
python3 calibrate_mic.py --device_name "USB"
python3 infer_vaaman.py --onnx model.onnx --config model_config.json --device_name "USB" \
    --min_rms_dbfs -50
```
Output:
```
[12:41:03.120] NO FOOTSTEP       | confidence= 91.1% | low_freq_ratio=0.12
[12:41:03.420] NO FOOTSTEP       | confidence=  quiet | low_freq_ratio=0.40
[12:41:03.720] FOOTSTEP DETECTED | confidence= 94.2% | low_freq_ratio=0.61
```
With `--debug` each line also shows the loudest 50 ms RMS, the peak (dBFS),
the probability, whether the window alone was a hit, and the compute time.

Options shared by `infer_live.py` and `infer_vaaman.py`:
```
--list_devices          index, host API, channels, default rate, opens at 16 kHz?
--device_name S         substring match; matches ranked by host API
                        (Windows: WASAPI > DirectSound > MME > WDM-KS)
--host_api S            restrict to a host API (WASAPI, DirectSound, MME, ALSA, ...)
--device_index N
--gain G                linear input gain (clipping is detected and reported)
--min_rms_dbfs D        energy floor: quieter windows are NO FOOTSTEP without
                        running the model (default -60; use calibrate_mic.py)
--prob_threshold P      default: tuned value from the model config
--min_low_freq_ratio R  default: tuned value from the model config
--smoothing_window N / --smoothing_min_hits K   (default 2 of 3)
--infer_interval_sec S  (default 0.3)
--latency {low,high}    PortAudio latency (default high: fewer overflows)
--input_wav FILE        run on a WAV file instead of a microphone
--max_sec S             stop after S seconds of audio
--debug
```

`calibrate_mic.py` records 5 s of silence and 5 s of walking and reports the
noise floor, footstep level and peak, DC offset and clipping, then suggests
`--gain` and `--min_rms_dbfs`. Both features are scale-invariant, so `--gain`
only shifts the measured levels, the energy floor and clipping; it does not
change what the model sees.

## Results (test split, same split as the original model)

| | original (`checkpoints/best_model.pt`) | v3 (`checkpoints/v3/final`) |
|---|---|---|
| recipe | — | original + `--dc_removal` |
| accuracy (argmax) | 0.912 | 0.931 |
| precision | 0.883 | 0.908 |
| recall | 0.994 | 0.992 |
| F1 | 0.935 | 0.949 |
| confusion matrix [[TN, FP], [FN, TP]] | [[662, 202], [10, 1530]] | [[710, 154], [12, 1528]] |
| tuned thresholds (val, recall >= 0.97) | p >= 0.48, ratio >= 0.01 | p >= 0.27, ratio >= 0.06 |
| test at tuned thresholds: P / R / F1 | 0.886 / 0.987 / 0.934 | 0.886 / 0.968 / 0.925 |

False alarms per ESC-50 class on test (argmax), original -> v3:
snoring 116 -> 64, door_wood_knock 40 -> 38, coughing 18 -> 22,
clapping 10 -> 12, sneezing 8 -> 10, laughing 6 -> 6, breathing 4 -> 2,
crying_baby 0 -> 0 (total 202 -> 154).

Validation comparison of the tried changes (2 seeds each, `results/experiments_val.md`):
only DC removal helped; label smoothing, cosine LR, 2+2 SpecAugment masks,
mixup, ESC-50 background mixing and oversampling of the worst classes did
not and are off by default. Ablation without the aux input (`--no_aux`):
test F1 0.927 / 0.950 (two seeds) vs. 0.949 / 0.945 with it.

Note: ESC-50 takes (A/B/...) of the same source recording are split as
separate files; 19 of 268 sources appear in more than one split. This is
kept so the numbers stay comparable with the original model.

## Design notes

- **Anti-leakage split**: splitting happens at the source-file level; all
  windows of a file inherit its split.
- **Identical preprocessing everywhere**: training, evaluation and both live
  detectors call the same `preprocessing/` functions, and every parameter
  (sample rate, mel parameters, `dc_removal`) travels with the model.
  The feature cache stores the linear stage of the same functions, so
  un-augmented cached features equal the uncached ones
  (`evaluate.py --no_cache` checks this).
- **Energy floor**: Log-Mel uses a per-window max reference and the ratio is
  a fraction, so a silent room and a loud sound look alike after
  normalisation. The floor checks the absolute level first.
- **DC removal**: the footstep recordings carry a DC offset (median 1.4 % of
  peak) that the ESC-50 negatives don't, and cheap USB mics add their own;
  without removal DC alone looks like low-frequency energy.
