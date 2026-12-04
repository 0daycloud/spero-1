"""Audio loading, resampling, writing and ffmpeg codec round-trips.

Every function returns float32 mono audio. WAV, FLAC and AIFF go through soundfile; everything else (MP3, Opus,
Ogg, WebM, M4A) is decoded by an ffmpeg subprocess at its native sample rate.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from functools import lru_cache
from math import gcd
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import soundfile as sf  # type: ignore[import-untyped]
from scipy.signal import firwin, resample_poly  # type: ignore[import-untyped]

try:
    import soxr as _soxr  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional fast resampler
    _soxr = None

Audio = npt.NDArray[np.float32]
Codec = Literal["mp3", "opus"]

SOUNDFILE_SUFFIXES = frozenset({".wav", ".flac", ".aif", ".aiff"})
SOUNDFILE_MAGIC = (b"RIFF", b"RF64", b"fLaC", b"FORM")
HOMEBREW_FFMPEG = Path("/opt/homebrew/bin/ffmpeg")
OPUS_RATES = frozenset({8000, 12000, 16000, 24000, 48000})
FFMPEG_TIMEOUT_S = 300.0
MAX_CHANNELS = 16


class AudioError(RuntimeError):
    pass


def as_mono(x: npt.ArrayLike) -> Audio:
    """Float32 mono audio from a (samples,) or (samples, channels) array; channels are averaged and signed or
    unsigned integer PCM is scaled to [-1, 1). Float32 mono input is returned as is, not copied."""
    raw = np.asarray(x)
    if np.issubdtype(raw.dtype, np.integer):
        info = np.iinfo(raw.dtype)
        half = (float(info.max) - float(info.min) + 1.0) / 2.0
        a = ((raw.astype(np.float64) - (float(info.min) + half)) / half).astype(np.float32)
    else:
        a = raw.astype(np.float32, copy=False)
    if a.ndim == 2:
        if a.shape[1] > MAX_CHANNELS:
            raise ValueError(f"shape {a.shape} looks channels-first; pass (samples, channels)")
        a = a.mean(axis=1, dtype=np.float32)
    if a.ndim != 1:
        raise ValueError(f"expected (samples,) or (samples, channels), got shape {a.shape}")
    return np.ascontiguousarray(a, dtype=np.float32)


@lru_cache(maxsize=1)
def ffmpeg_binary() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    if HOMEBREW_FFMPEG.is_file():
        return str(HOMEBREW_FFMPEG)
    raise AudioError("ffmpeg not found on PATH or at /opt/homebrew/bin/ffmpeg")


def has_ffmpeg() -> bool:
    try:
        ffmpeg_binary()
    except AudioError:
        return False
    return True


def _run_ffmpeg(args: list[str]) -> None:
    cmd = [ffmpeg_binary(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args]
    proc = subprocess.run(cmd, capture_output=True, timeout=FFMPEG_TIMEOUT_S, check=False)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip()[-500:]
        raise AudioError(f"ffmpeg failed ({proc.returncode}): {tail}")


def _read_soundfile(source: str | io.BytesIO) -> tuple[Audio, int]:
    data, sr = sf.read(source, dtype="float32", always_2d=True)
    return as_mono(data), int(sr)


def _decode_ffmpeg(path: Path) -> tuple[Audio, int]:
    with tempfile.TemporaryDirectory(prefix="spero-dec-") as tmp:
        out = Path(tmp) / "decoded.wav"
        _run_ffmpeg(["-i", str(path.absolute()), "-map", "0:a:0", "-c:a", "pcm_f32le", str(out)])
        return _read_soundfile(str(out))


def load_audio(source: str | Path | bytes) -> tuple[Audio, int]:
    """Decode a file path or encoded bytes to (float32 mono, native sample rate)."""
    if isinstance(source, bytes):
        if source[:4] in SOUNDFILE_MAGIC:
            try:
                return _read_soundfile(io.BytesIO(source))
            except sf.LibsndfileError:
                pass
        with tempfile.TemporaryDirectory(prefix="spero-src-") as tmp:
            path = Path(tmp) / "source.bin"
            path.write_bytes(source)
            return _decode_ffmpeg(path)
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() in SOUNDFILE_SUFFIXES:
        try:
            return _read_soundfile(str(path))
        except sf.LibsndfileError:
            pass
    return _decode_ffmpeg(path)


@lru_cache(maxsize=32)
def _resample_filter(up: int, down: int) -> npt.NDArray[np.float64]:
    max_rate = max(up, down)
    taps = firwin(2 * 32 * max_rate + 1, 0.97 / max_rate, window=("kaiser", 8.6))
    return np.asarray(taps, dtype=np.float64)


def resample(x: npt.ArrayLike, sr_from: int, sr_to: int) -> Audio:
    """High-quality audio resampling: uses `soxr.resample(..., quality="HQ")` when `soxr` is installed, falling back
    to polyphase resampling with a Kaiser (beta 8.6) FIR (cutoff 0.97 of the lower Nyquist) when `soxr` is absent.
    Preserves contiguous float32 1-D mono output."""
    a = as_mono(x)
    if sr_from <= 0 or sr_to <= 0:
        raise ValueError("sample rates must be positive")
    if sr_from == sr_to or a.size == 0:
        return a.copy()
    if _soxr is not None and sr_from >= 1000 and sr_to >= 1000:
        y = _soxr.resample(a, sr_from, sr_to, quality="HQ")
        if y.size > 0:
            return np.ascontiguousarray(y, dtype=np.float32)
    g = gcd(sr_from, sr_to)
    up, down = sr_to // g, sr_from // g
    y = resample_poly(a.astype(np.float64), up, down, window=_resample_filter(up, down))
    return np.ascontiguousarray(y, dtype=np.float32)


def fit_length(x: Audio, n: int) -> Audio:
    """Trim or zero-pad at the end to exactly n samples."""
    if x.size >= n:
        return np.ascontiguousarray(x[:n])
    return np.concatenate([x, np.zeros(n - x.size, dtype=np.float32)])


def write_wav(
    path: str | Path,
    x: npt.ArrayLike,
    sr: int,
    subtype: Literal["PCM_16", "PCM_24", "FLOAT"] = "PCM_16",
) -> Path:
    a = as_mono(x)
    if subtype != "FLOAT":
        a = np.clip(a, -1.0, 1.0)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), a, sr, format="WAV", subtype=subtype)
    return out


def write_flac(path: str | Path, x: npt.ArrayLike, sr: int, bits: Literal[16, 24] = 16) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), np.clip(as_mono(x), -1.0, 1.0), sr, format="FLAC", subtype=f"PCM_{bits}")
    return out


def encode_lossy(x: npt.ArrayLike, sr: int, codec: Codec = "mp3", kbps: int = 128) -> bytes:
    """Encode with ffmpeg: MP3 via libmp3lame, Opus via libopus in Ogg. Returns the encoded file's bytes."""
    a = as_mono(x)
    if codec == "mp3":
        args, suffix = ["-c:a", "libmp3lame", "-b:a", f"{kbps}k"], "mp3"
        if sr > 48000:
            args += ["-ar", "48000"]
    elif codec == "opus":
        args, suffix = ["-c:a", "libopus", "-b:a", f"{kbps}k"], "ogg"
        if sr not in OPUS_RATES:
            args += ["-ar", "48000"]
    else:
        raise ValueError(f"unknown codec {codec!r}")
    with tempfile.TemporaryDirectory(prefix="spero-enc-") as tmp:
        src, enc = Path(tmp) / "source.wav", Path(tmp) / f"encoded.{suffix}"
        write_wav(src, a, sr, subtype="FLOAT")
        _run_ffmpeg(["-i", str(src), *args, str(enc)])
        return enc.read_bytes()


def lossy_round_trip(x: npt.ArrayLike, sr: int, codec: Codec = "mp3", kbps: int = 128) -> Audio:
    """Encode and decode, then return audio at the input rate and exact input length."""
    a = as_mono(x)
    decoded, decoded_sr = load_audio(encode_lossy(a, sr, codec, kbps))
    return fit_length(resample(decoded, decoded_sr, sr), a.size)
