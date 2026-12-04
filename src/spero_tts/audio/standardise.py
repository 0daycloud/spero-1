"""AA-style playback standardisation (docs/ruler-design.md §4).

AA converts every clip to one playback format and normalises loudness; the target is not published. We use mono,
24 kHz, -20 LUFS integrated (ITU-R BS.1770-4) and a -1 dBTP true-peak ceiling. The ceiling is enforced by lowering
the whole clip's gain, never by a limiter or compressor, so the clip's dynamics are untouched and a peaky clip simply
ends up quieter than the target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pyloudnorm  # type: ignore[import-untyped]

from spero_tts.audio.io import Audio, as_mono, lossy_round_trip, resample

AA_SAMPLE_RATE = 24000
AA_LOUDNESS_LUFS = -20.0
AA_CEILING_DBTP = -1.0
AA_MP3_KBPS = 128
TRUE_PEAK_OVERSAMPLE = 4
BS1770_BLOCK_S = 0.4
SILENCE_DB = -120.0


@dataclass(frozen=True, slots=True)
class StandardiseReport:
    input_lufs: float
    gain_db: float
    output_lufs: float
    output_true_peak_dbtp: float
    peak_limited: bool


def integrated_loudness(x: npt.ArrayLike, sr: int) -> float:
    """BS.1770-4 integrated loudness in LUFS; clips shorter than one 400 ms block use a single whole-clip block.
    Silence returns -inf."""
    a = as_mono(x).astype(np.float64)
    if a.size == 0:
        return -math.inf
    block = min(BS1770_BLOCK_S, (a.size - 0.5) / sr)
    value = float(pyloudnorm.Meter(sr, block_size=block).integrated_loudness(a))
    return value if math.isfinite(value) else -math.inf


def true_peak_dbtp(x: npt.ArrayLike, oversample: int = TRUE_PEAK_OVERSAMPLE) -> float:
    """Peak of the signal interpolated at `oversample` times its rate, in dB relative to full scale."""
    a = as_mono(x)
    if a.size == 0:
        return SILENCE_DB
    peak = float(np.max(np.abs(resample(a, 1, oversample))))
    return 20.0 * math.log10(peak) if peak > 0 else SILENCE_DB


def standardise_with_report(
    x: npt.ArrayLike,
    sr: int,
    *,
    target_lufs: float = AA_LOUDNESS_LUFS,
    ceiling_dbtp: float = AA_CEILING_DBTP,
) -> tuple[Audio, StandardiseReport]:
    y = resample(as_mono(x), sr, AA_SAMPLE_RATE)
    if y.size == 0:
        raise ValueError("cannot standardise an empty clip")
    input_lufs = integrated_loudness(y, AA_SAMPLE_RATE)
    gain_db = target_lufs - input_lufs if math.isfinite(input_lufs) else 0.0
    peak_after_gain = true_peak_dbtp(y) + gain_db
    limited = peak_after_gain > ceiling_dbtp
    if limited:
        gain_db -= peak_after_gain - ceiling_dbtp
    out = (y.astype(np.float64) * 10.0 ** (gain_db / 20.0)).astype(np.float32)
    report = StandardiseReport(
        input_lufs=input_lufs,
        gain_db=gain_db,
        output_lufs=integrated_loudness(out, AA_SAMPLE_RATE),
        output_true_peak_dbtp=true_peak_dbtp(out),
        peak_limited=limited,
    )
    return out, report


def standardise_like_aa(x: npt.ArrayLike, sr: int) -> tuple[Audio, int]:
    """Mono, 24 kHz, -20 LUFS, -1 dBTP (gain only). Returns (audio, 24000)."""
    out, _ = standardise_with_report(x, sr)
    return out, AA_SAMPLE_RATE


def mp3_round_trip(x: npt.ArrayLike, sr: int, kbps: int = AA_MP3_KBPS) -> tuple[Audio, int]:
    """MP3 encode and decode with ffmpeg (libmp3lame); same rate and length as the input."""
    return lossy_round_trip(x, sr, "mp3", kbps), sr


def aa_variants(x: npt.ArrayLike, sr: int) -> dict[str, Audio]:
    """The §4 playback variants at 24 kHz: standardised, and standardised then MP3 at 128 kbps."""
    std, std_sr = standardise_like_aa(x, sr)
    mp3, _ = mp3_round_trip(std, std_sr)
    return {"aa": std, f"aa_mp3_{AA_MP3_KBPS}": mp3}
