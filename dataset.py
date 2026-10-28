"""
dataset.py

Scans dataset/footstep and dataset/no_footstep, splits by SOURCE FILE
(not by chunk) into train/val/test to prevent leakage, and returns
(log_mel_tensor, aux_feature_tensor, label) triples.

Features are computed once per window and cached on disk (see
`build_feature_cache`): the cache holds the *linear* mel power and the
(low, total) energies behind the low-frequency ratio. The final log-mel
and ratio are produced per sample with the same functions live inference
uses, so un-augmented samples are bit-identical to the uncached path.
Augmentation runs on the fly in the power domain:
  - background noise / ESC-50 mixing: power addition (random-phase
    approximation of adding the waveforms),
  - time shift: circular roll of frames (the ratio is invariant to a
    circular shift, the log-mel is approximated at the window edges),
  - SpecAugment on the final log-mel.
Random gain is folded into the noise level, since both features are
invariant to the overall signal scale.
"""

import glob
import hashlib
import json
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing.audio import load_wav_mono, normalize_amplitude, preprocess_window
from preprocessing.features import (
    DEFAULT_PARAMS, compute_low_freq_energies, compute_mel_power,
    log_mel_from_power, low_freq_ratio_from_energies, spec_augment,
)

LABEL_NAMES = ["no_footstep", "footstep"]
CACHE_VERSION = 1
CACHE_DIR = ".cache/features"

ESC50_CLASSES = [
    "dog", "rooster", "pig", "cow", "frog", "cat", "hen", "insects", "sheep", "crow",
    "rain", "sea_waves", "crackling_fire", "crickets", "chirping_birds", "water_drops",
    "wind", "pouring_water", "toilet_flush", "thunderstorm", "crying_baby", "sneezing",
    "clapping", "breathing", "coughing", "footsteps", "laughing", "brushing_teeth",
    "snoring", "drinking_sipping", "door_wood_knock", "mouse_click", "keyboard_typing",
    "door_wood_creaks", "can_opening", "washing_machine", "vacuum_cleaner", "clock_alarm",
    "clock_tick", "glass_breaking", "helicopter", "chainsaw", "siren", "car_horn",
    "engine", "train", "church_bells", "airplane", "fireworks", "hand_saw",
]
_ESC50_NAME = re.compile(r"^\d+-\d+-[A-Z]-(\d+)\.wav$", re.IGNORECASE)


@dataclass
class Segment:
    source_path: str
    label: int
    start_sample: int


def esc50_class(path: str) -> Optional[int]:
    """ESC-50 class id from a `<fold>-<id>-<take>-<class>.wav` name, else None."""
    m = _ESC50_NAME.match(os.path.basename(path))
    return int(m.group(1)) if m else None


def esc50_class_name(class_id: Optional[int]) -> str:
    if class_id is None:
        return "other"
    if 0 <= class_id < len(ESC50_CLASSES):
        return f"{class_id}:{ESC50_CLASSES[class_id]}"
    return str(class_id)


def _list_wavs(folder: str) -> List[str]:
    return sorted(glob.glob(os.path.join(folder, "*.wav")) +
                  glob.glob(os.path.join(folder, "*.WAV")))


def build_segment_index(dataset_root: str, sr: int, duration_sec: float,
                        hop_sec: float = 0.5) -> List[Segment]:
    import librosa
    segments = []
    for label, cls in enumerate(LABEL_NAMES):
        folder = os.path.join(dataset_root, cls)
        for f in _list_wavs(folder):
            try:
                dur = librosa.get_duration(path=f)
            except Exception:
                continue
            n_samples = int(dur * sr)
            win = int(duration_sec * sr)
            hop = int(hop_sec * sr)
            if n_samples <= win:
                segments.append(Segment(f, label, 0))
            else:
                start = 0
                while start < n_samples - 1:
                    segments.append(Segment(f, label, start))
                    start += hop
                    if start + win > n_samples:
                        break
    return segments


def split_by_source_file(segments: List[Segment], seed: int = 42,
                         train_frac: float = 0.70,
                         val_frac: float = 0.15) -> Tuple[List[Segment], List[Segment], List[Segment]]:
    rng = random.Random(seed)
    files_by_class = {0: set(), 1: set()}
    for s in segments:
        files_by_class[s.label].add(s.source_path)

    train_files, val_files, test_files = set(), set(), set()
    for label, files in files_by_class.items():
        files = sorted(files)
        rng.shuffle(files)
        n = len(files)
        n_train = max(1, int(n * train_frac)) if n > 2 else n
        n_val = max(1, int(n * val_frac)) if n > 2 else 0
        n_train = min(n_train, n)
        n_val = min(n_val, max(0, n - n_train))
        train_files.update(files[:n_train])
        val_files.update(files[n_train:n_train + n_val])
        test_files.update(files[n_train + n_val:])

    train_segs = [s for s in segments if s.source_path in train_files]
    val_segs = [s for s in segments if s.source_path in val_files]
    test_segs = [s for s in segments if s.source_path in test_files]
    return train_segs, val_segs, test_segs


def class_counts(segments: Sequence[Segment]) -> dict:
    counts = {0: 0, 1: 0}
    for s in segments:
        counts[s.label] += 1
    return counts


# ---------------------------------------------------------------------------
# Feature cache
# ---------------------------------------------------------------------------

@dataclass
class FeatureCache:
    """Per-segment linear features for every segment in `segments` (same order).
    `mel_power` is memory-mapped lazily so DataLoader workers (spawned on
    Windows) share the OS page cache instead of pickling the array."""
    directory: str
    segments: List[Segment]
    energies: np.ndarray            # (N, 2): low-band energy, total energy
    noise_energies: np.ndarray      # (K, 2) for unit-variance white noise
    _mel_power: Optional[np.ndarray] = field(default=None, repr=False)
    _noise_mel_power: Optional[np.ndarray] = field(default=None, repr=False)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_mel_power"] = None
        state["_noise_mel_power"] = None
        return state

    @property
    def mel_power(self) -> np.ndarray:
        if self._mel_power is None:
            self._mel_power = np.load(os.path.join(self.directory, "mel_power.npy"), mmap_mode="r")
        return self._mel_power

    @property
    def noise_mel_power(self) -> np.ndarray:
        if self._noise_mel_power is None:
            self._noise_mel_power = np.load(os.path.join(self.directory, "noise_mel_power.npy"))
        return self._noise_mel_power

    def index_of(self) -> Dict[Tuple[str, int], int]:
        return {(s.source_path, s.start_sample): i for i, s in enumerate(self.segments)}


def _window_features(window: np.ndarray, sr: int, duration_sec: float, mel_params: dict,
                     dc_removal: bool) -> Tuple[np.ndarray, float, float]:
    window = preprocess_window(window, sr, duration_sec, dc_removal=dc_removal)
    mel_power = compute_mel_power(window, **mel_params)
    low, total = compute_low_freq_energies(window, sample_rate=sr)
    return mel_power.astype(np.float32), low, total


def _file_features(args) -> List[Tuple[np.ndarray, float, float]]:
    path, starts, sr, duration_sec, mel_params, dc_removal = args
    full = normalize_amplitude(load_wav_mono(path, target_sr=sr))
    win = int(duration_sec * sr)
    return [_window_features(full[s:s + win], sr, duration_sec, mel_params, dc_removal)
            for s in starts]


def _cache_key(segments: Sequence[Segment], sr: int, duration_sec: float,
               mel_params: dict, dc_removal: bool) -> str:
    h = hashlib.sha1()
    h.update(json.dumps(dict(v=CACHE_VERSION, sr=sr, dur=duration_sec, mel=mel_params,
                             dc=dc_removal), sort_keys=True).encode())
    for s in segments:
        st = os.stat(s.source_path)
        h.update(f"{os.path.abspath(s.source_path)}|{st.st_size}|{st.st_mtime_ns}|"
                 f"{s.label}|{s.start_sample}\n".encode())
    return h.hexdigest()[:16]


def build_feature_cache(segments: List[Segment], sr: int, duration_sec: float,
                        mel_params: Optional[dict] = None, dc_removal: bool = False,
                        cache_root: str = CACHE_DIR, num_workers: int = 8,
                        n_noise: int = 256) -> FeatureCache:
    """Load (or compute once and store) the linear features of all segments."""
    mel_params = dict(mel_params or DEFAULT_PARAMS)
    key = _cache_key(segments, sr, duration_sec, mel_params, dc_removal)
    directory = os.path.join(cache_root, key)
    energies_path = os.path.join(directory, "energies.npy")

    if not os.path.exists(energies_path):
        print(f"Building feature cache in {directory} (one-off) ...")
        os.makedirs(directory, exist_ok=True)
        win = int(duration_sec * sr)
        n_frames = 1 + win // mel_params["hop_length"]
        by_file: Dict[str, List[int]] = {}
        for i, s in enumerate(segments):
            by_file.setdefault(s.source_path, []).append(i)

        mel = np.lib.format.open_memmap(os.path.join(directory, "mel_power.npy"), mode="w+",
                                        dtype=np.float32,
                                        shape=(len(segments), mel_params["n_mels"], n_frames))
        energies = np.zeros((len(segments), 2), dtype=np.float64)
        jobs = [(path, [segments[i].start_sample for i in idx], sr, duration_sec,
                 mel_params, dc_removal) for path, idx in by_file.items()]
        with ProcessPoolExecutor(max_workers=max(1, num_workers)) as pool:
            for idx, results in zip(by_file.values(), pool.map(_file_features, jobs, chunksize=4)):
                for i, (p, low, total) in zip(idx, results):
                    mel[i] = p
                    energies[i] = (low, total)
        mel.flush()
        del mel

        rng = np.random.default_rng(0)
        noise = [_window_features(rng.standard_normal(win).astype(np.float32), sr,
                                  duration_sec, mel_params, dc_removal)
                 for _ in range(n_noise)]
        np.save(os.path.join(directory, "noise_mel_power.npy"), np.stack([n[0] for n in noise]))
        np.save(os.path.join(directory, "noise_energies.npy"),
                np.array([(n[1], n[2]) for n in noise], dtype=np.float64))
        np.save(energies_path, energies)  # written last: marks the cache complete

    return FeatureCache(directory=directory, segments=list(segments),
                        energies=np.load(energies_path),
                        noise_energies=np.load(os.path.join(directory, "noise_energies.npy")))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

@dataclass
class AugmentConfig:
    noise_max: float = 0.01          # white-noise std (file peak = 1) before gain
    gain_db: float = 6.0             # +-gain applied relative to the noise
    max_shift_sec: float = 0.1
    n_freq_masks: int = 1
    freq_mask_width: int = 8
    n_time_masks: int = 1
    time_mask_width: int = 8
    mix_prob: float = 0.0            # prob. of mixing a training negative under a footstep
    mix_snr_db: Tuple[float, float] = (0.0, 20.0)


class FootstepDataset(Dataset):
    """Cached-feature dataset. `indices` select rows of `cache`; `background`
    (optional) are cache rows used as interferers for footstep mixing."""

    def __init__(self, cache: FeatureCache, indices: Sequence[int], sr: int = 16000,
                 mel_params: Optional[dict] = None, augment: bool = False,
                 aug: Optional[AugmentConfig] = None,
                 background: Optional[Sequence[int]] = None, seed: int = 0):
        self.cache = cache
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.array([cache.segments[i].label for i in self.indices], dtype=np.int64)
        self.sr = sr
        self.mel_params = mel_params or DEFAULT_PARAMS
        self.augment = augment
        self.aug = aug or AugmentConfig()
        self.background = np.asarray(background if background is not None else [], dtype=np.int64)
        self.rng = np.random.default_rng(seed)
        self.shift_frames = int(round(self.aug.max_shift_sec * sr / self.mel_params["hop_length"]))

    def __len__(self) -> int:
        return len(self.indices)

    def segment(self, i: int) -> Segment:
        return self.cache.segments[self.indices[i]]

    def _augmented_power(self, row: int, label: int) -> Tuple[np.ndarray, float, float]:
        rng, a, c = self.rng, self.aug, self.cache
        power = np.array(c.mel_power[row], dtype=np.float32)
        low, total = c.energies[row]

        if label == 1 and len(self.background) and rng.random() < a.mix_prob:
            k = int(self.background[rng.integers(len(self.background))])
            k_low, k_total = c.energies[k]
            if k_total > 0 and total > 0:
                snr_db = rng.uniform(*a.mix_snr_db)
                g = total / (k_total * 10.0 ** (snr_db / 10.0))
                power += np.float32(g) * c.mel_power[k]
                low, total = low + g * k_low, total + g * k_total

        gain = 10.0 ** (rng.uniform(-a.gain_db, a.gain_db) / 20.0)
        var = (rng.uniform(0.0, a.noise_max) / gain) ** 2
        if var > 0:
            r = int(rng.integers(len(c.noise_energies)))
            power += np.float32(var) * c.noise_mel_power[r]
            low, total = low + var * c.noise_energies[r, 0], total + var * c.noise_energies[r, 1]

        if self.shift_frames > 0:
            power = np.roll(power, int(rng.integers(-self.shift_frames, self.shift_frames + 1)),
                            axis=1)
        return power, low, total

    def __getitem__(self, i: int):
        row, label = int(self.indices[i]), int(self.labels[i])
        if self.augment:
            power, low, total = self._augmented_power(row, label)
        else:
            power, (low, total) = self.cache.mel_power[row], self.cache.energies[row]

        log_mel = log_mel_from_power(power)
        if self.augment:
            a = self.aug
            log_mel = spec_augment(log_mel, a.n_freq_masks, a.freq_mask_width,
                                   a.n_time_masks, a.time_mask_width, rng=self.rng)

        x = torch.from_numpy(log_mel).unsqueeze(0)
        aux = torch.tensor([low_freq_ratio_from_energies(low, total)], dtype=torch.float32)
        return x, aux, label


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: give each worker its own reproducible RNG."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % (2 ** 32))


def load_splits(dataset_root: str, sr: int, duration_sec: float, hop_sec: float,
                mel_params: dict, dc_removal: bool, seed: int = 42,
                num_workers: int = 8) -> Tuple[FeatureCache, List[int], List[int], List[int]]:
    """Index the dataset, split by source file, and return the feature cache
    plus the cache rows of the train / val / test segments."""
    segments = build_segment_index(dataset_root, sr, duration_sec, hop_sec)
    if not segments:
        raise RuntimeError(f"No segments found under '{dataset_root}'.")
    train_segs, val_segs, test_segs = split_by_source_file(segments, seed=seed)
    cache = build_feature_cache(segments, sr, duration_sec, mel_params, dc_removal,
                                num_workers=num_workers)
    pos = cache.index_of()
    rows = lambda segs: [pos[(s.source_path, s.start_sample)] for s in segs]
    return cache, rows(train_segs), rows(val_segs), rows(test_segs)
