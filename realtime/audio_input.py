"""
realtime/audio_input.py

Microphone (and WAV-file) input shared by infer_live.py, infer_vaaman.py
and calibrate_mic.py. Everything downstream receives mono float32 blocks
at the model's sample rate, whatever the device delivers.

Pipeline:
  PortAudio callback  -> only copies the block into a bounded queue and
                         counts status flags (no work in the audio thread)
  main thread         -> AudioConditioner: int->float, downmix all
                         channels, gain, clipping detection, stateful
                         soxr resampling to the model rate

Device selection on Windows: the same mic is listed once per host API
(MME, DirectSound, WASAPI, WDM-KS) with different channel counts and
default rates, and MME truncates names to 31 characters. Name matches
are therefore ranked by host API preference (WASAPI first on Windows),
and every candidate (device, rate, channels, dtype) is actually opened,
falling back to the next one on failure.
"""

import queue
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np

try:
    import sounddevice as sd
except OSError:  # PortAudio missing
    print("ERROR: could not load PortAudio / sounddevice. On Linux install it with:\n"
          "  sudo apt install libportaudio2   (or portaudio19-dev)\n  pip install sounddevice",
          file=sys.stderr)
    raise

try:
    import soxr
except ImportError:  # librosa >= 0.10 depends on soxr, so this is rare
    soxr = None

HOSTAPI_PREFERENCE = {
    "win32": ["Windows WASAPI", "Windows DirectSound", "MME", "Windows WDM-KS"],
    "linux": ["ALSA", "JACK Audio Connection Kit", "OSS"],
    "darwin": ["Core Audio"],
}
CLIP_LEVEL = 0.999
DTYPE_SCALE = {"float32": 1.0, "int16": 1.0 / 32768.0, "int32": 1.0 / 2147483648.0}


def _hostapi_names() -> List[str]:
    return [h["name"] for h in sd.query_hostapis()]


def _hostapi_rank(name: str) -> int:
    pref = HOSTAPI_PREFERENCE.get(sys.platform, [])
    return pref.index(name) if name in pref else len(pref)


def _supports(device: int, sr: int, channels: int, dtype: str) -> bool:
    try:
        sd.check_input_settings(device=device, samplerate=sr, channels=channels, dtype=dtype)
        return True
    except Exception:
        return False


def list_input_devices(target_sr: int = 16000) -> None:
    """Print every input device with host API, channels, default rate and
    whether it opens directly at the model rate (no resampling needed)."""
    apis = _hostapi_names()
    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) \
        else sd.default.device
    print(f"{'idx':>3}  {'host API':20s} {'ch':>3} {'default Hz':>10} {str(target_sr) + ' Hz':>8}"
          f"  name")
    for idx, info in enumerate(sd.query_devices()):
        if info["max_input_channels"] <= 0:
            continue
        api = apis[info["hostapi"]]
        direct = "yes" if _supports(idx, target_sr, 1, "float32") or \
            _supports(idx, target_sr, info["max_input_channels"], "float32") else "no"
        mark = " *" if idx == default_in else ""
        print(f"{idx:>3}  {api:20s} {info['max_input_channels']:>3} "
              f"{int(info['default_samplerate']):>10} {direct:>8}  {info['name']}{mark}")
    print("\n* = system default input. Preferred host API order here: "
          f"{HOSTAPI_PREFERENCE.get(sys.platform, ['(any)'])}")
    print("Select with --device_name <substring> [--host_api <name>] or --device_index <idx>.")


def candidate_devices(device_index: Optional[int], device_name: Optional[str],
                      host_api: Optional[str]) -> List[int]:
    """Input device indices to try, best first."""
    devices = sd.query_devices()
    apis = _hostapi_names()
    if device_index is not None:
        return [device_index]

    inputs = [i for i, d in enumerate(devices) if d["max_input_channels"] > 0]
    if host_api:
        inputs = [i for i in inputs if host_api.lower() in apis[devices[i]["hostapi"]].lower()]
        if not inputs:
            raise SystemExit(f"ERROR: no input device on a host API matching '{host_api}'. "
                             f"Host APIs: {apis}")
    if device_name:
        needle = device_name.lower()
        matches = [i for i in inputs if needle in devices[i]["name"].lower()]
        if not matches:
            print(f"ERROR: no input device matched name '{device_name}'.\n")
            list_input_devices()
            raise SystemExit(1)
        return sorted(matches, key=lambda i: (_hostapi_rank(apis[devices[i]["hostapi"]]), i))

    # No device given: the default input of each host API, preferred API first.
    defaults = []
    for h in sorted(sd.query_hostapis(), key=lambda h: _hostapi_rank(h["name"])):
        idx = h.get("default_input_device", -1)
        if idx is not None and idx >= 0 and idx in inputs and idx not in defaults:
            defaults.append(idx)
    return defaults or [None]


def candidate_formats(device: Optional[int], target_sr: int) -> List[Tuple[int, int, str]]:
    """(samplerate, channels, dtype) combinations the device accepts, best first:
    the model rate before the native rate (no resampling), all channels before
    one (so stereo/array mics are downmixed rather than reduced to channel 0),
    float32 before integer formats."""
    try:
        info = sd.query_devices(device, kind="input")
        native_sr = int(info["default_samplerate"])
        max_ch = max(1, int(info["max_input_channels"]))
    except Exception:
        native_sr, max_ch = target_sr, 1
    rates = list(dict.fromkeys([target_sr, native_sr, 48000, 44100, 32000, 22050]))
    channels = list(dict.fromkeys([min(max_ch, 8), 2, 1]))
    channels = [c for c in channels if c <= max_ch]
    return [(sr, ch, dt) for sr in rates for ch in channels for dt in ("float32", "int16", "int32")
            if _supports(device, sr, ch, dt)]


@dataclass
class ConditionerStats:
    samples: int = 0
    clipped_in: int = 0        # samples at full scale before gain (mic/ADC clipping)
    clipped_out: int = 0       # samples clipped to +-1 after --gain

    def reset(self) -> None:
        self.samples = self.clipped_in = self.clipped_out = 0


class AudioConditioner:
    """Turns raw device blocks into mono float32 at `target_sr`: dtype scaling,
    downmix of all channels, gain, clipping detection, stateful resampling."""

    def __init__(self, in_sr: int, target_sr: int, dtype: str = "float32", gain: float = 1.0):
        self.in_sr, self.target_sr = in_sr, target_sr
        self.scale = np.float32(DTYPE_SCALE[dtype])
        self.gain = np.float32(gain)
        self.stats = ConditionerStats()
        self.resampler = None
        if in_sr != target_sr:
            if soxr is None:
                raise RuntimeError(f"Device runs at {in_sr} Hz and soxr is not installed "
                                   f"(pip install soxr) to resample to {target_sr} Hz.")
            self.resampler = soxr.ResampleStream(in_sr, target_sr, 1, dtype="float32",
                                                 quality="HQ")

    def process(self, block: np.ndarray, last: bool = False) -> np.ndarray:
        """Condition one (frames, channels) block; `last` flushes the resampler."""
        x = block.astype(np.float32, copy=False)
        x = x.mean(axis=1) if x.ndim == 2 and x.shape[1] > 1 else x.reshape(-1)
        if self.scale != 1.0:
            x = x * self.scale
        self.stats.samples += len(x)
        self.stats.clipped_in += int(np.count_nonzero(np.abs(x) >= CLIP_LEVEL))
        if self.gain != 1.0:
            x = x * self.gain
            over = np.abs(x) > 1.0
            n_over = int(np.count_nonzero(over))
            if n_over:
                self.stats.clipped_out += n_over
                np.clip(x, -1.0, 1.0, out=x)
        if self.resampler is not None:
            x = self.resampler.resample_chunk(x, last=last)
        return x


class StatusMonitor:
    """Counts PortAudio status flags and conditioner clipping, and prints a
    single summary line at most every `interval_sec` instead of one per block."""

    def __init__(self, interval_sec: float = 5.0):
        self.interval = interval_sec
        self.flags: Counter = Counter()
        self.dropped = 0
        self._lock = threading.Lock()
        self._last = time.monotonic()

    def add_status(self, status) -> None:
        with self._lock:
            for flag in ("input_overflow", "input_underflow", "output_overflow",
                         "output_underflow", "priming_output"):
                if getattr(status, flag, False):
                    self.flags[flag] += 1

    def add_dropped(self) -> None:
        with self._lock:
            self.dropped += 1

    def maybe_report(self, stats: Optional[ConditionerStats] = None, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last < self.interval:
            return
        with self._lock:
            flags, dropped = dict(self.flags), self.dropped
            self.flags.clear()
            self.dropped = 0
        parts = [f"{n}x {f}" for f, n in flags.items()]
        if dropped:
            parts.append(f"{dropped} blocks dropped (processing too slow)")
        if stats is not None and stats.samples:
            if stats.clipped_in:
                parts.append(f"input clipping on {100 * stats.clipped_in / stats.samples:.2f}% "
                             "of samples (lower the mic level in the OS mixer)")
            if stats.clipped_out:
                parts.append(f"--gain clipping on {100 * stats.clipped_out / stats.samples:.2f}% "
                             "of samples (lower --gain)")
            stats.reset()
        if parts:
            print(f"[mic] last {now - self._last:.0f}s: " + "; ".join(parts), file=sys.stderr)
        self._last = now


class MicrophoneSource:
    """Opens the best working input stream and yields conditioned blocks."""

    def __init__(self, target_sr: int, device_index: Optional[int] = None,
                 device_name: Optional[str] = None, host_api: Optional[str] = None,
                 block_sec: float = 0.05, gain: float = 1.0, latency: str = "high",
                 queue_sec: float = 5.0):
        self.target_sr = target_sr
        self.monitor = StatusMonitor()
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(
            maxsize=max(4, int(round(queue_sec / block_sec))))
        self.stream, self.description = self._open(
            candidate_devices(device_index, device_name, host_api), block_sec, latency)
        self.conditioner = AudioConditioner(self.capture_sr, target_sr, self.capture_dtype, gain)

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            self.monitor.add_status(status)
        try:
            self._q.put_nowait(indata.copy())
        except queue.Full:
            self.monitor.add_dropped()

    def _open(self, devices: Sequence[Optional[int]], block_sec: float, latency: str):
        apis = _hostapi_names()
        errors = []
        for dev in devices:
            info = sd.query_devices(dev, kind="input")
            label = f"[{dev}] {info['name']} ({apis[info['hostapi']]})"
            for sr, ch, dtype in candidate_formats(dev, self.target_sr):
                try:
                    stream = sd.InputStream(device=dev, samplerate=sr, channels=ch, dtype=dtype,
                                            blocksize=int(round(block_sec * sr)),
                                            latency=latency, callback=self._callback)
                except Exception as e:  # noqa: BLE001 -- PortAudio raises various types
                    errors.append(f"{label} {sr}Hz/{ch}ch/{dtype}: {e}")
                    continue
                self.capture_sr, self.capture_channels, self.capture_dtype = sr, ch, dtype
                return stream, f"{label} at {sr} Hz, {ch} ch, {dtype}"
            errors.append(f"{label}: no accepted (rate, channels, dtype) combination")
        print("ERROR: could not open any input stream. Tried:\n  " + "\n  ".join(errors))
        list_input_devices(self.target_sr)
        raise SystemExit(1)

    def __enter__(self) -> "MicrophoneSource":
        self.stream.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stream.stop()
        self.stream.close()

    def blocks(self) -> Iterator[np.ndarray]:
        """Conditioned mono float32 blocks at target_sr, forever."""
        while True:
            try:
                raw = self._q.get(timeout=1.0)
            except queue.Empty:
                print("[mic] no audio for 1 s -- is the device still connected?", file=sys.stderr)
                continue
            out = self.conditioner.process(raw)
            self.monitor.maybe_report(self.conditioner.stats)
            if len(out):
                yield out


class WavFileSource:
    """Feeds a WAV file through the same conditioner in device-sized blocks,
    to test the live pipeline without a microphone (--input_wav)."""

    def __init__(self, path: str, target_sr: int, block_sec: float = 0.05, gain: float = 1.0,
                 realtime: bool = False):
        import soundfile as sf
        self.data, self.capture_sr = sf.read(path, dtype="float32", always_2d=True)
        self.capture_channels, self.capture_dtype = self.data.shape[1], "float32"
        self.block = int(round(block_sec * self.capture_sr))
        self.realtime = realtime
        self.monitor = StatusMonitor()
        self.conditioner = AudioConditioner(self.capture_sr, target_sr, "float32", gain)
        self.description = (f"WAV file {path} at {self.capture_sr} Hz, "
                            f"{self.capture_channels} ch")

    def __enter__(self) -> "WavFileSource":
        return self

    def __exit__(self, *exc) -> None:
        pass

    def blocks(self) -> Iterator[np.ndarray]:
        for start in range(0, len(self.data), self.block):
            out = self.conditioner.process(self.data[start:start + self.block],
                                           last=start + self.block >= len(self.data))
            self.monitor.maybe_report(self.conditioner.stats)
            if self.realtime:
                time.sleep(self.block / self.capture_sr)
            if len(out):
                yield out
