"""A streamed take's audio on its way out: where it starts, how loud it is, where it ends (`docs/stream.md`).

The whole-file path cuts a take to its speech, brings it to -20 LUFS and pads it (`spero.renderer.join`). All three
read the whole take, and a stream has only what has been decoded so far (`spero.renderer.stream_decode`), so `Shaper`
does what can be done as the pieces come. What it sends is a function of the take alone, not of where the pieces
happened to be cut: every decision is made on the take's own 10 ms frames.

- **Start.** Nothing is sent until a sound: the first frame at or above `on_db` that the next frame follows (one loud
  frame alone is a click). `lead_s` before it is kept and faded in. The join's detector sets its threshold from the
  whole take's loud and quiet frames; this one is fixed, near that detector's median threshold on the served voices'
  takes, and low rather than high: a start that is early sends a little of the model's lead-in, a start that is late
  would cut a soft onset.
- **End.** Audio is sent up to `tail_s` after the last sound so far. What is quieter than that waits: it goes out when
  a sound follows it (a pause inside the take, kept whole) and is dropped when the take ends first. The last 20 ms
  sent always wait for the next piece too, so that the take's end can be faded out.
- **Level** (`Leveller`). No gain can be set from a take that has not been heard, and the gain the join gives is not
  one number per voice: it spans about 15 dB between a voice's takes (`reports/stream/`). So the gain is ridden: it
  starts at the join's median gain and moves, no faster than `slew_db_s`, towards what the take's loud frames so far
  say, trusted fully once `trust_s` of the take has been heard. A frame is never raised past `ceiling`. A whole file
  is always at -20 LUFS; a stream lands within a few dB of it, and its first half second can swell or dip on the way.

A take in which no sound is found is sent whole at its end, untouched, as the join keeps such a take whole.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from spero_tts.audio.pauses import FRAME_S, frame_levels_db, frame_samples

Audio = npt.NDArray[np.float32]
HOLD_FRAMES = 2
"""Frames of sendable audio that wait for the next piece: the fade at the take's end is cut from them."""


@dataclass(frozen=True, slots=True)
class StreamSettings:
    on_db: float = -55.0
    """A frame at or above this level is sound."""
    lead_s: float = 0.06
    tail_s: float = 0.15
    fade_s: float = 0.012
    level: bool = True
    """Ride the gain (module docstring). Off, the take goes out at the level the model made it."""
    prior_db: float = 2.0
    """The gain a stream starts at: the join's median gain on the served voices' takes."""
    loudness_offset_db: float = -17.8
    """The join's gain for a take is about this minus the level of its loud frames (measured, `reports/stream/`)."""
    gate_db: float = 20.0
    """Frames within this of the loudest so far are the loud ones."""
    trust_s: float = 0.6
    slew_db_s: float = 25.0
    low_db: float = -8.0
    high_db: float = 12.0
    ceiling: float = 0.89
    """No sample is raised past this (-1 dBFS)."""


VOICE_LEVELS = Path(__file__).resolve().parents[1] / "data" / "voice-levels.json"
"""Each voice's fitted level, by public voice id (`load_voice_levels`)."""
LEVEL_FIELDS = ("prior_db", "loudness_offset_db")
"""What a voice's fitted level sets; every other setting is `StreamSettings()`'s, but `OPTIONAL_LEVEL_FIELDS`."""
OPTIONAL_LEVEL_FIELDS = ("high_db",)
"""What a voice's fitted level may also set: the highest raise (`StreamSettings.high_db`, +12 dB when not given)."""


def load_voice_levels(path: Path = VOICE_LEVELS) -> dict[str, StreamSettings]:
    """The ridden gain fitted to each voice (`docs/stream.md`, "A voice's fitted level"): a starting gain and a target
    per public voice id, and optionally the highest raise, the rest `StreamSettings()`'s. A voice that is not listed
    has no fitted level: its stream is
    today's, and it is not made public for `stream` until it has one and a reading of its own. Anything but the file's
    own form is an error (`ValueError`), never a silent default."""
    return parse_voice_levels(path.read_bytes(), str(path))


def parse_voice_levels(raw: bytes, path: str = "voice levels") -> dict[str, StreamSettings]:
    """`load_voice_levels` on bytes already read (so that what is hashed is what is parsed)."""
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("voices"), dict):
        raise ValueError(f"{path}: expected an object with a `voices` object")
    out: dict[str, StreamSettings] = {}
    for voice, fitted in data["voices"].items():
        if not isinstance(fitted, dict) or set(LEVEL_FIELDS) - set(fitted):
            raise ValueError(f"{path}: {voice!r} needs {', '.join(LEVEL_FIELDS)}")
        values = {name: fitted[name] for name in (*LEVEL_FIELDS, *OPTIONAL_LEVEL_FIELDS) if name in fitted}
        if any(isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) for v in values.values()):
            raise ValueError(f"{path}: {voice!r}'s levels must be numbers")
        out[str(voice)] = StreamSettings(
            prior_db=float(values["prior_db"]),
            loudness_offset_db=float(values["loudness_offset_db"]),
            high_db=float(values.get("high_db", StreamSettings().high_db)),
        )
    return out


@dataclass(frozen=True, slots=True)
class StreamProfile:
    """How a worker streams (`reports/stream/candidate-2-dev-2026-11-17.md`): the shaper's settings (one
    for every voice, or with `fitted` the voice's fitted level, `load_voice_levels`), the first take's talker sampling
    (`spero.renderer.fast_loop.RowSampling`'s public form; None: the served sampling) and the choice of the take by
    its opening ((frames, rule) of `spero.renderer.opening`; None: take 0). `v1` is the stream as it has been served;
    a worker streams so unless `SPERO_STREAM_PROFILE` names another (`spero.serve.worker.stream_profile`). Under any
    profile a request's `fitted_level` also asks for the voice's fitted level (`spero.serve.worker`)."""

    level: StreamSettings = StreamSettings()
    row0: tuple[tuple[str, float | int], ...] | None = None
    opening: tuple[int, str] | None = None
    fitted: bool = False

    def row0_settings(self) -> dict[str, float | int] | None:
        return None if self.row0 is None else dict(self.row0)

    def level_for(self, voice: str, fitted: Mapping[str, StreamSettings]) -> StreamSettings:
        """The shaper's settings for a stream in `voice` (a public voice id): its fitted level when this profile takes
        it and there is one, else `level`."""
        return fitted.get(voice, self.level) if self.fitted else self.level


STREAM_PROFILES: dict[str, StreamProfile] = {
    "v1": StreamProfile(),
    "level2": StreamProfile(fitted=True),
    "opening13": StreamProfile(opening=(13, "whisper")),
    "opening19": StreamProfile(opening=(19, "whisper")),
    "cand2": StreamProfile(fitted=True, opening=(13, "both")),
    "cand2-ctc": StreamProfile(fitted=True, opening=(13, "ctc")),
    "cand2-ctc6": StreamProfile(fitted=True, opening=(6, "ctc")),
    "cand2-ctc8": StreamProfile(fitted=True, opening=(8, "ctc")),
    "cand2-ctc10": StreamProfile(fitted=True, opening=(10, "ctc")),
}
"""The profiles a development worker can stream with (`spero.serve.worker.stream_profile` refuses any other on a
serving machine but `v1` and `level2`). `v1` is the default and the served stream; `level2` is the fitted level with
take 0, nothing else (the gate's candidate `cand2-level`); the ones with an opening hold the opening back to choose a
take, and no public request reaches them."""


def pcm16(audio: Audio) -> bytes:
    """Little-endian 16-bit samples, clipped at full scale."""
    return (np.clip(audio, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()


class Leveller:
    """The ridden gain (module docstring): `apply` takes the take's frames in order, from its first sound on, and
    returns them levelled. A frame's gain reads that frame, the ones before it, and the peak of the one after it:
    it ends no higher than the next frame can take, so the ceiling never makes the gain step down between two
    samples."""

    def __init__(self, sample_rate: int, settings: StreamSettings) -> None:
        self.settings = settings
        self._rate = sample_rate
        self._frame = frame_samples(sample_rate, FRAME_S)
        self._step = settings.slew_db_s * FRAME_S
        self._trust_frames = max(1.0, settings.trust_s / FRAME_S)
        self._levels: list[float] = []
        self._top = -math.inf
        self._power = 0.0
        self._count = 0
        self.gain_db = settings.prior_db
        """The gain at the end of the last frame applied."""

    def _loudness(self, level: float) -> float:
        """The level of the loud frames so far, this one included."""
        self._levels.append(level)
        if level > self._top:  # a new loudest frame moves the gate: count again
            self._top = level
            gate = self._top - self.settings.gate_db
            loud = [x for x in self._levels if x >= gate]
            self._power, self._count = sum(10.0 ** (x / 10.0) for x in loud), len(loud)
        elif level >= self._top - self.settings.gate_db:
            self._power += 10.0 ** (level / 10.0)
            self._count += 1
        return 10.0 * math.log10(self._power / self._count)

    def apply(self, audio: Audio, ahead: Audio | None = None) -> Audio:
        """`audio` levelled. `ahead` is what follows it in the take, a frame of it at most, when there is any."""
        settings = self.settings
        out = np.array(audio, dtype=np.float32, copy=True)
        count = -(-out.size // self._frame)
        peaks = [float(np.max(np.abs(out[i * self._frame : (i + 1) * self._frame]))) for i in range(count)]
        peaks.append(float(np.max(np.abs(ahead))) if ahead is not None and ahead.size else 0.0)
        for index, level in enumerate(frame_levels_db(out, self._rate)):
            frame = out[index * self._frame : (index + 1) * self._frame]
            loudness = self._loudness(float(level))
            trust = min(1.0, len(self._levels) / self._trust_frames)
            want = settings.prior_db + trust * (settings.loudness_offset_db - loudness - settings.prior_db)
            want = min(max(want, settings.low_db), settings.high_db)
            before = self.gain_db
            if len(self._levels) == 1 and peaks[index] > 0.0:  # the first frame: nothing looked ahead to it
                before = min(before, 20.0 * math.log10(settings.ceiling / peaks[index]))
            gain = before + min(max(want - before, -self._step), self._step)
            peak = max(peaks[index], peaks[index + 1])
            if peak > 0.0:
                gain = min(gain, 20.0 * math.log10(settings.ceiling / peak))
            ramp = np.linspace(before, gain, frame.size, dtype=np.float64)
            frame *= (10.0 ** (ramp / 20.0)).astype(np.float32)
            self.gain_db = gain
        return out


class Shaper:
    """One stream's pieces in, what to send out (module docstring). `add` returns the audio to send now, which is
    empty until the take's first sound."""

    def __init__(self, sample_rate: int, settings: StreamSettings | None = None) -> None:
        self.sample_rate = sample_rate
        self.settings = settings or StreamSettings()
        self._frame = frame_samples(sample_rate, FRAME_S)
        self._lead = round(self.settings.lead_s * sample_rate) // self._frame * self._frame
        self._tail = round(self.settings.tail_s * sample_rate) // self._frame * self._frame
        self._fade = round(self.settings.fade_s * sample_rate)
        self._hold = HOLD_FRAMES * self._frame
        self._leveller = Leveller(sample_rate, self.settings) if self.settings.level else None
        self._buffer: Audio = np.zeros(0, dtype=np.float32)
        """Audio not sent yet. Its first sample is on one of the take's frame boundaries."""
        self._due = 0
        """How many of the buffer's samples lie before the end of the last sound so far plus the tail."""
        self._quiet_lead = 0
        """Samples at the buffer's head that precede the first sound: sent, but not for the leveller to judge by."""
        self.started = False
        self.sent = 0
        """Samples sent so far."""
        self.skipped = 0
        """Samples dropped before the first sound."""

    def _ramp(self, samples: int) -> Audio:
        return np.asarray(0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, samples)), dtype=np.float32)

    def _level(self, audio: Audio, ahead: Audio) -> Audio:
        """What is about to be sent, levelled (`ahead` is the frame after it, for the leveller). The lead-in before
        the first sound goes out at the starting gain; a click in it (one loud frame is not a start) is held to the
        ceiling sample by sample."""
        if self._leveller is None or audio.size == 0:
            return audio
        lead = min(self._quiet_lead, audio.size)
        self._quiet_lead -= lead
        ceiling = self.settings.ceiling
        head = np.clip(audio[:lead] * np.float32(10.0 ** (self._leveller.gain_db / 20.0)), -ceiling, ceiling)
        return np.concatenate([head.astype(np.float32), self._leveller.apply(audio[lead:], ahead)])

    def add(self, audio: npt.ArrayLike, final: bool) -> Audio:
        buffer = np.concatenate([self._buffer, np.asarray(audio, dtype=np.float32).reshape(-1)])
        # A frame cut short by the end of this piece is judged when the rest of it has come.
        frames = -(-buffer.size // self._frame) if final else buffer.size // self._frame
        loud = np.flatnonzero(frame_levels_db(buffer, self.sample_rate)[:frames] >= self.settings.on_db)
        if not self.started:
            pairs = loud[:-1][np.diff(loud) == 1] if loud.size > 1 else loud[:0]
            if not pairs.size:
                if not final:  # everything so far is held, so that a take with no sound at all can go out whole
                    self._buffer = buffer
                    return np.zeros(0, dtype=np.float32)
                self._buffer = np.zeros(0, dtype=np.float32)
                self.started = True
                self.sent = buffer.size
                return buffer
            onset = int(pairs[0]) * self._frame
            start = max(0, onset - self._lead)
            self.skipped = start
            self._quiet_lead = onset - start
            buffer = buffer[start:]
            loud = loud[loud >= start // self._frame] - start // self._frame
            n = min(self._fade, buffer.size)
            if n > 1:
                buffer[:n] *= self._ramp(n)
            self.started = True
        if loud.size:
            self._due = max(self._due, (int(loud[-1]) + 1) * self._frame + self._tail)
        send = min(self._due, buffer.size)
        if final:
            out = self._level(buffer[:send], buffer[send : send + self._frame])
            n = min(self._fade, out.size)
            if n > 1:
                out[-n:] *= self._ramp(n)[::-1]
            self._buffer = np.zeros(0, dtype=np.float32)
        else:
            send = max(0, send - self._hold) // self._frame * self._frame
            out = self._level(buffer[:send], buffer[send : send + self._frame])
            self._buffer = buffer[send:]
            self._due -= send
        self.sent += out.size
        return out
