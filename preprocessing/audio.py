"""
preprocessing/audio.py

Raw-audio level preprocessing shared identically by training and live
inference: load, mono, resample, DC removal, normalize, fixed-length
windowing.
"""

import numpy as np
import librosa


def load_wav_mono(path: str, target_sr: int = 16000) -> np.ndarray:
    y, _ = librosa.load(path, sr=target_sr, mono=True)
    return y.astype(np.float32)


def remove_dc(y: np.ndarray) -> np.ndarray:
    """Subtract the window mean. Cheap USB mics often carry a DC offset,
    and the training footstep recordings carry more DC than the ESC-50
    negatives, so without this DC alone looks like 'low-frequency energy'."""
    return (y - np.mean(y, dtype=np.float64)).astype(np.float32)


def normalize_amplitude(y: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    peak = np.max(np.abs(y))
    if peak < eps:
        return y
    return y / peak


def to_fixed_length(y: np.ndarray, sr: int, duration_sec: float = 1.0,
                    random_crop: bool = False) -> np.ndarray:
    target_len = int(duration_sec * sr)
    cur_len = len(y)
    if cur_len == target_len:
        return y
    if cur_len < target_len:
        return np.pad(y, (0, target_len - cur_len), mode="constant")
    if random_crop:
        start = np.random.randint(0, cur_len - target_len + 1)
    else:
        start = (cur_len - target_len) // 2
    return y[start:start + target_len]


def preprocess_window(chunk: np.ndarray, sr: int = 16000, duration_sec: float = 1.0,
                      dc_removal: bool = False) -> np.ndarray:
    """Final per-window step before feature extraction, used by the dataset,
    evaluation and both live detectors. `chunk` is already peak-normalised
    (per source file in training, per window live -- both features are
    scale-invariant, so the two are equivalent)."""
    chunk = to_fixed_length(chunk.astype(np.float32, copy=False), sr, duration_sec)
    if dc_removal:
        chunk = remove_dc(chunk)
    return chunk


def preprocess_buffer(y: np.ndarray, sr: int = 16000, duration_sec: float = 1.0,
                      dc_removal: bool = False) -> np.ndarray:
    """Live path: per-window peak normalisation, then `preprocess_window`."""
    y = normalize_amplitude(y.astype(np.float32, copy=False))
    return preprocess_window(y, sr, duration_sec, dc_removal=dc_removal)
