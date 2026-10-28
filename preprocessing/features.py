"""
preprocessing/features.py

Log-Mel Spectrogram extraction (identical for training/eval/live), a
low-frequency energy ratio auxiliary feature (footsteps are low-freq
thumps; speech/claps/etc are broadband/high-freq -- this feature helps
the model, and the live detectors, tell them apart), and SpecAugment
(training-only augmentation on the spectrogram itself).

Both features are computed in two stages so training can cache the
expensive first stage and still augment on the fly:
  1. linear power: mel power spectrogram, and (low, total) energy
  2. normalisation: power -> clipped [0, 1] log-mel, energies -> ratio
`compute_log_mel_spectrogram` / `compute_low_freq_ratio` just chain the
two stages, so cached and uncached paths give identical values.
"""

from functools import lru_cache
from typing import Optional, Tuple

import numpy as np
import librosa

DEFAULT_PARAMS = dict(
    sample_rate=16000,
    n_fft=1024,
    hop_length=320,
    win_length=1024,
    n_mels=64,
)

LOW_FREQ_CUTOFF_HZ = 150.0


@lru_cache(maxsize=8)
def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Mel filterbank (n_mels, 1 + n_fft // 2), built once per parameter set."""
    return librosa.filters.mel(sr=sample_rate, n_fft=n_fft, n_mels=n_mels).astype(np.float32)


def compute_mel_power(y: np.ndarray,
                      sample_rate: int = 16000,
                      n_fft: int = 1024,
                      hop_length: int = 320,
                      win_length: int = 1024,
                      n_mels: int = 64) -> np.ndarray:
    """Linear mel power spectrogram, numerically equal to
    librosa.feature.melspectrogram(power=2.0) but with a cached filterbank."""
    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                        center=True, pad_mode="constant")
    power = stft.real ** 2 + stft.imag ** 2
    return mel_filterbank(sample_rate, n_fft, n_mels) @ power


def log_mel_from_power(mel_power: np.ndarray) -> np.ndarray:
    """Per-window max-referenced dB, mapped from [-80, 0] dB to [0, 1]."""
    log_mel = librosa.power_to_db(mel_power, ref=np.max)
    log_mel = (log_mel + 80.0) / 80.0
    return np.clip(log_mel, 0.0, 1.0).astype(np.float32)


def compute_log_mel_spectrogram(y: np.ndarray,
                                sample_rate: int = 16000,
                                n_fft: int = 1024,
                                hop_length: int = 320,
                                win_length: int = 1024,
                                n_mels: int = 64) -> np.ndarray:
    return log_mel_from_power(compute_mel_power(
        y, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length,
        win_length=win_length, n_mels=n_mels))


def compute_low_freq_energies(y: np.ndarray, sample_rate: int = 16000,
                              cutoff_hz: float = LOW_FREQ_CUTOFF_HZ) -> Tuple[float, float]:
    """(energy below cutoff_hz, total energy) of the window's spectrum."""
    n = len(y)
    if n == 0:
        return 0.0, 0.0
    spectrum = np.fft.rfft(y)
    energy = spectrum.real ** 2 + spectrum.imag ** 2
    n_low = int(np.floor(cutoff_hz * n / sample_rate)) + 1  # bins with freq <= cutoff
    return float(np.sum(energy[:n_low])), float(np.sum(energy))


def low_freq_ratio_from_energies(low: float, total: float) -> float:
    return float(low / (total + 1e-12))


def compute_low_freq_ratio(y: np.ndarray, sample_rate: int = 16000,
                           cutoff_hz: float = LOW_FREQ_CUTOFF_HZ) -> float:
    """
    Fraction of signal energy below cutoff_hz. Footsteps are dominated
    by a low-frequency thump; speech, claps, and most confusable sounds
    carry much more energy above this cutoff. Used both as an auxiliary
    input to the CNN and as an explicit safety gate at inference time.
    """
    return low_freq_ratio_from_energies(*compute_low_freq_energies(y, sample_rate, cutoff_hz))


def extract_features(window: np.ndarray, mel_params: dict) -> Tuple[np.ndarray, float]:
    """(log_mel (n_mels, n_frames), low_freq_ratio) for one preprocessed window."""
    log_mel = compute_log_mel_spectrogram(
        window,
        sample_rate=mel_params["sample_rate"],
        n_fft=mel_params["n_fft"],
        hop_length=mel_params["hop_length"],
        win_length=mel_params["win_length"],
        n_mels=mel_params["n_mels"],
    )
    return log_mel, compute_low_freq_ratio(window, sample_rate=mel_params["sample_rate"])


def spec_augment(log_mel: np.ndarray, n_freq_masks: int = 1, freq_mask_width: int = 8,
                 n_time_masks: int = 1, time_mask_width: int = 8,
                 rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Randomly zero out frequency and time bands. Applied only during
    training (see dataset.py) -- forces the model to not over-rely on
    any single narrow band or time slice, which matters more as the
    negative class grows more acoustically diverse (speech, claps, etc).
    """
    rng = rng if rng is not None else np.random.default_rng()
    log_mel = log_mel.copy()
    n_mels, n_frames = log_mel.shape

    for _ in range(n_freq_masks):
        if n_mels <= freq_mask_width:
            continue
        f0 = int(rng.integers(0, n_mels - freq_mask_width))
        log_mel[f0:f0 + freq_mask_width, :] = 0.0

    for _ in range(n_time_masks):
        if n_frames <= time_mask_width:
            continue
        t0 = int(rng.integers(0, n_frames - time_mask_width))
        log_mel[:, t0:t0 + time_mask_width] = 0.0

    return log_mel
