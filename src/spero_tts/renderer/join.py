"""Joining chosen takes into one clip: edge trim, loudness matching and short natural pauses.

Each chosen take is trimmed to its speech (the energy VAD of `spero.audio.pauses`, keeping `lead_s` before the first
speech and `tail_s` after the last, with short fades so no edge clicks), then brought to `target_lufs` integrated
loudness (BS.1770-4, `spero.audio.standardise`): every chunk lands at the same loudness, so a chunk rendered louder
or quieter than its neighbours cannot make a level jump at the seam. Between takes goes silence set by what follows
the chunk: a sentence end, a paragraph break, or a clause mark where a sentence was cut. The defaults match AA's
playback standardisation (-20 LUFS, -1 dBTP; `docs/ruler-design.md` §4).

A take whose true peak would pass `ceiling_dbtp` at the target is handled by `peak`:

- `"gain"` (the default, join v1): the whole take's gain is lowered by the excess; nothing is compressed or limited.
  One loud transient therefore makes the whole take quiet, and in a passage each chunk is lowered by its own amount,
  so the level steps at the seams (`docs/v2-plan.md` D1b).
- `"limit"` (join v2): the take stays at the target and a look-ahead true-peak limiter (`limiter_gain`) takes the
  peaks down to the ceiling. A peak that needs more than `limit_max_db` gives the excess to the whole take's gain, as
  v1 does, so nothing is squashed by more than that. No make-up gain and no second loudness pass: the limiter's small
  loss of loudness stays. A take that needs no lowering comes out exactly as in `"gain"` mode.

A take's end is kept by `tail` (`TAIL_MODES`):

- `"fixed"` (the default): `tail_s` after the energy VAD's last speech, then a `fade_s` fade: what the take holds
  after that is cut, and its room tone switches off in 12 ms (spero-f1's sits about 7 dB over spero-m1's;
  `reports/join/tail-dev-2026-11-18.md`).
- `"follow"` (off by default, `TAIL_VERSION` tail-2.1; `follow_span`): it keeps everything the fixed tail keeps and
  fades none of it. A 10 ms frame is **sound** when it stands `tail_above_floor_db` or more over the take's own floor
  (its quietest frames) and at `tail_floor_at_target_dbfs` or more as the join will serve it (the take brought to
  `target_lufs`). From the last sound frame inside the fixed tail's window (from the last speech to `tail_s` after
  it), the end follows the sound on, frame by frame, while it lasts; the raised-cosine fade of `tail_fade_s` starts
  after the last sound frame or after the fixed tail's own end, whichever is later, over the room tone that follows,
  and the kept span ends there, never more than `tail_max_s` after the last speech. The fade covers room tone only:
  a sound that starts again after the dip (a breath) ends the span where it starts. Where the cap ends the span (a
  sound followed all the way to it, or a fade that would run past it), the fade of `tail_fade_s` ends at the cap and
  starts before it, over the end of what was followed, never inside what the fixed tail keeps: a sound is faded out
  there, not switched off. Where the take itself ends first, the fade is as short as the fixed tail's (`fade_s`) rather
  than reaching back into what the fixed tail keeps whole.
  What the end keeps past the fixed tail's end (`Kept.beyond_s`) is taken off the pause after the piece, so the next
  piece starts where it would with the fixed tail (a pause is never made shorter than none), and the take's gain is
  the fixed tail's: its loudness is measured on what the fixed tail keeps, the followed tail left out.

A take may also be **ridden** (off by default; `ride_curve`): a slow gain within the take follows its voiced
short-term level toward the take's own median voiced level, so a take that fades (the served model's do:
`docs/v2-plan.md` D1c) ends about as loud as it began. Bounded: at most `ride_boost_max_db` up and `ride_cut_max_db`
down, no faster than `ride_slew_db_per_s`, nothing on a take whose kept span is shorter than `ride_min_s`, and a pause
never gets more than the speech either side of it. A take's **kept span**, for the rider, is what the fixed tail keeps
of it (`kept_span`, from its `start` to its `fixed_end`): from the start of its first speech to the end of its last,
the pauses inside included, with the join's margins (`lead_s` before, `tail_s` after); "16 s" is that span, not
seconds of speech alone. It comes before the peak handling, so the true-peak bound holds as before. A take it leaves
alone comes out exactly as without it. Three stages (`RIDE_MODES`):

- `"after"` (ride-1): the join rides the take the checks chose, just before its loudness is matched. The checks never
  hear the ridden take, so a defect it makes audible (speech past the text in a faded end) is served. Development
  only, and never with the followed tail.
- `"before"` (ride-2, version `RIDE2_VERSION`): the renderer rides a chunk's takes before the checks score them
  (`ride_take`), so the checks hear what will be served. Whether a chunk is ridden is decided once, on its first take's
  kept span (`ride_decision`), and holds for all its takes, its repairs and its split parts, so the checks never weigh a
  ridden take against one left alone. Development only: its 4 s window evens dynamics as well as drift.
- `"trend"` (ride-3.3, version `RIDE3_VERSION`): ridden before the checks, as ride-2.1, but the gain is the take's
  slow fall only (`trend_curve`): a straight line through its voiced level, compensated from the middle of the voiced
  span, so a fade is restored and the take's own dynamics are left as they are (`reports/join/ride3-dev-2026-11-18.md`);
  a line that rises is left alone, and `ride_residual_fall_db` of every fall is left too. A chunk is ridden when the
  median kept span of its first round's takes is `ride_min_s` or more (`round_decision`); a take under
  `RIDE_TAKE_MIN_S` is never ridden, and a split chunk's parts are not ridden (`spero.renderer.engine`). The stage
  `on` of the serving switch.

With either stage that rides before the checks, `ride_take` finds the take's whole kept span (`Kept`, with the tail as
set) on the take as rendered, rides it, and hands the span with the ridden take; the join keeps exactly that span
(`trim`'s and `Joiner.add`'s `span`): a ridden take is cut, faded and placed by the same span, and levelled on the same
part of it, as it would be unridden, and the join rides nothing itself. **With the followed tail** the rider reads and
rides only the fixed part of the span (to `fixed_end`), so turning the tail on or off never changes which takes are
ridden or by how much; what the followed tail keeps past `fixed_end` gets the ride's last gain, as the pause before a
take's last speech does, and its fade and its reach are the ones found on the take before the ride.

The joiner works chunk by chunk, so render-ahead can hand each finished chunk to a listener before the next is done.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.ndimage import minimum_filter1d  # type: ignore[import-untyped]

from spero_tts.audio.io import as_mono, resample
from spero_tts.audio.pauses import VadConfig, frame_levels_db, frame_samples, speech_mask, speech_segments
from spero_tts.audio.signal import _voicing
from spero_tts.audio.standardise import TRUE_PEAK_OVERSAMPLE, integrated_loudness, true_peak_dbtp

Audio = npt.NDArray[np.float32]
Gain = npt.NDArray[np.float64]

PAUSES_S: dict[str, float] = {"sentence": 0.38, "paragraph": 0.75, "clause": 0.2, "word": 0.06, "end": 0.0}
"""Silence after a chunk, by what follows it (`spero.renderer.text.Boundary`)."""
PUNCTUATION_PAUSES_S: dict[str, float] = {
    "?": 0.46,
    "!": 0.42,
    "\u2026": 0.52,
    "...": 0.52,
    ".": 0.36,
    ";": 0.26,
    ":": 0.24,
    "\u2014": 0.24,
    "\u2013": 0.24,
    ",": 0.18,
}
"""Conversational punctuation-aware seam pauses when `JoinSettings.punctuation_pauses=True`."""
PAUSE_JITTER_S = 0.022
"""Deterministic text-salted micro-jitter (`+-22 ms`) breaking metronomic AI pause feel."""
COMFORT_FLOOR_MAX_AMP = 1.25e-3
"""Maximum peak comfort room-tone amplitude (~-58 dBFS) when `JoinSettings.comfort_floor=True`."""

PEAK_MODES = ("gain", "limit")
"""`JoinSettings.peak`: lower the whole take (v1), or limit its peaks (v2)."""
LIMIT_VERSION = "limit-2"
"""The limiter's version, in a limit-mode record (`JoinSettings.public`). The record names the look-ahead, release and
depth; this names everything else that makes its audio: the constants below, the meter's oversampling
(`TRUE_PEAK_OVERSAMPLE`), the algorithm (`limiter_gain`, `_limit`) and the defaults of limit mode's settings. **Any
change to them bumps it**, so that other audio never sits under the same record; `tests/test_join_limit.py` pins this
version's output by hash.

- `limit-1` (2026-11-16): a release of 80 ms. Its gate reading failed clause 4 of `docs/join-limiter.md` by one piece
  (`reports/join/gate-reading-2026-11-17.md`): a peak of depth d leaves about 0.29 d at 100 ms. Its output is still
  made by this code with `limit_release_s=0.08` (the test pins both).
- `limit-2` (2026-11-17): the release's default is 50 ms (a full 6 dB peak leaves about 0.8 dB at 100 ms); the
  algorithm and every other setting as in limit-1."""
LIMIT_PASSES = 3
"""Limiter passes at most; then what still passes the ceiling comes off the whole take."""
LIMIT_HEADROOM_DB = 0.005
"""The first pass aims this far under the ceiling. A pass lands a little over its aim (the gain's own slope under the
interpolation filter, and float32 rounding): on speech-like takes by at most 0.0007 dB (80 synthetic takes), so aimed
at the ceiling itself about half of them would need a second pass and its `LIMIT_RETRY_DB`, and with this headroom
none of 240 did; on bursts of white noise, by up to 0.019 dB, so some still take a second pass (38 of 295 limited
bursts in a sweep on 2026-11-16, 13 of 2,285 limited cases in the review). The second pass then brings them under."""
LIMIT_RETRY_DB = 0.05
"""A pass that leaves the true peak over the ceiling runs again against a ceiling lowered by the overshoot plus this."""
LIMIT_FLOOR_DB = 0.001
"""A release tail under this is none: the exponential tail ends there, and the samples after it are exactly what the
take's gain made them. It never undercuts what a sample needs (the look-ahead's own reduction is kept as it is)."""

RIDE_MODES = ("off", "after", "before", "trend")
"""`JoinSettings.ride`: leave each take's level within it as rendered ("off"); ride the chosen take in the join, after
the checks chose it ("after", ride-1); or ride every take before the checks score it, so the join is handed takes
already ridden and rides nothing itself ("before", ride-2.1, and "trend", ride-3: `ride_take`, called by
`spero.renderer.engine`). Module docstring."""
RIDE_BEFORE = ("before", "trend")
"""The stages that ride a take before the checks score it."""
RIDE_VERSION = "ride-1"
"""The in-join rider's version, in a record that rides after the choice (`JoinSettings.public`): the record names its
settings; this names the constants below and the algorithm (`ride_curve`). Any change to them bumps it
(`tests/test_join_ride.py` pins its output by hash)."""
RIDE2_VERSION = "ride-2.1"
"""The rider before the checks (`ride_take`): `ride_curve` on the take's kept span, the gain held flat outside it;
decided once per chunk (`ride_decision`), and the join keeping the span the take was ridden on. Any change to it, or to
`ride_curve`, bumps it (pinned by hash). ride-2, measured on development texts on 2026-11-18, decided per take and let
the join trim the ridden take again."""
RIDE3_VERSION = "ride-3.3"
"""The trend rider (`trend_curve`): a Theil-Sen line through the take's per-second voiced level, from the middle of its
voiced span, falls only, of which the gain takes out what falls beyond `JoinSettings.ride_residual_fall_db` over the
voiced span, inside the caps and the slew; decided per chunk on its first round (`round_decision`), never on a take
under `RIDE_TAKE_MIN_S`, the span kept. Any change to it, or to the constants it reads, bumps it (pinned by hash).
ride-3 (2026-11-18) also flattened rises, decided on take 0 alone, rode split parts, fitted on 3 seconds and held its
boost by a guard; the second review found each of those wrong. ride-3.1 (2026-11-18) rode any fall at all: a take whose
line falls 0.2 dB was ridden by 0.2 dB, and a calm ending by intent was flattened as a fade is (the third review).
ride-3.2 (2026-11-18) left a fall of 2 dB or less alone and took out the whole of any larger one, which flattened what
a voice that does not fade keeps (the made voices fall a median 1.16 and 1.82 dB on long texts) and lifted some
spero-m1 ends above their starts. ride-3.3 (2026-11-19) leaves `ride_residual_fall_db` of every fall and takes out the
rest: nothing when the line falls by that or less, continuous at the threshold."""
RIDE_VERSIONS = {"after": RIDE_VERSION, "before": RIDE2_VERSION, "trend": RIDE3_VERSION}
RIDE_FRAME_S = 0.02
RIDE_MIN_VOICING = 0.5
RIDE_RANGE_DB = 30.0
"""The frames the rider reads are the gate's detector's own (`spero.audio.signal.level_jumps`): 20 ms, speech to the
energy VAD, periodic (voicing at least 0.5) and within 30 dB of the take's loud voiced frames (its 95th percentile)."""
RIDE_MIN_VOICED_S = 2.0
"""A take with less voiced speech than this is not ridden: there is no level to follow."""
RIDE_FLOOR_DB = 0.01
"""A ride that would move no frame by more than this is none: the take is left exactly as it was."""
RIDE_TREND_FRAMES = 10
RIDE_TREND_SECONDS = 8
"""ride-3.1's trend is fitted on the median voiced level of each second of the take that holds at least 10 voiced
frames, and only with at least 8 such seconds (with 3, a sparse take with no fade could be tilted by 5.6 dB)."""
RIDE_TAKE_MIN_S = 12.0
"""ride-3.1 never rides a take whose kept span is shorter than this, whatever its chunk decided."""

TAIL_MODES = ("fixed", "follow")
"""`JoinSettings.tail`: keep `tail_s` after the last speech ("fixed"), or follow the sound down ("follow")."""
TAIL_VERSION = "tail-2.1"
"""The end that follows the sound down (`follow_span`), in a "follow" record (`JoinSettings.public`): the record names
its settings; this names the algorithm and the constants below. Any change to them bumps it (pinned by hash). All
development only, never served:

- tail-1 (2026-11-18) faded over the last 100 ms of a span that ended where the fixed tail ends, from 50 ms after the
  last speech: it turned down sound the fixed tail delivers whole, which tail-2 never does
  (`reports/join/tail2-dev-2026-11-18.md`).
- tail-2 (2026-11-18): where a followed sound reached the cap, the span ended there with a 12 ms fade, the switch-off
  the followed tail exists to remove (the second review). tail-2.1 fades it over `tail_fade_s` ending at the cap; on
  every other take its output is tail-2's."""
TAIL_FRAME_S = 0.01
TAIL_FLOOR_PERCENTILE = 10.0
"""The end is followed on 10 ms frames, and the take's floor is the 10th percentile of their levels: the energy VAD's
own measure of the take's quietest frames (`spero.audio.pauses.speech_mask`)."""


@dataclass(frozen=True, slots=True)
class JoinSettings:
    target_lufs: float = -20.0
    ceiling_dbtp: float = -1.0
    lead_s: float = 0.06
    tail_s: float = 0.15
    fade_s: float = 0.012
    start_s: float = 0.12
    """Silence before the first chunk."""
    end_s: float = 0.3
    """Silence after the last chunk."""
    pauses: Mapping[str, float] = field(default_factory=lambda: dict(PAUSES_S))
    peak: str = "gain"
    """How a take whose true peak would pass the ceiling is handled (module docstring): "gain" or "limit"."""
    limit_lookahead_s: float = 0.005
    """The limiter's look-ahead, and its smoothing window: the reduction is complete at the peak and its onset is a
    ramp of this length. The window is the look-ahead by design: a longer one would leave the peak short of it."""
    limit_release_s: float = 0.05
    """The time constant of the limiter's release: a one-pole decay of the reduction (in dB) once no peak needs it.
    50 ms from `limit-2` (80 ms in `limit-1`)."""
    limit_max_db: float = 6.0
    """The deepest the limiter goes; a peak that needs more gives the excess to the whole take's gain."""
    ride: str = "off"
    """Ride the level within each take (module docstring, `RIDE_MODES`): "off", "after" (ride-1), "before" (ride-2.1)
    or "trend" (ride-3.3)."""
    ride_window_s: float = 4.0
    """The span of speech, centred on a frame, whose voiced frames' median level is the take's level there: longer
    than a phrase, so the rider follows the take's slow fall and not its prosody (`reports/join/ride-dev-2026-11-17.md`
    has the numbers behind each of the rider's defaults)."""
    ride_boost_max_db: float = 6.0
    """The most the rider raises any part of a take (a long take's quiet end is a median 4.4 dB under its median)."""
    ride_cut_max_db: float = 6.0
    """The most the rider lowers any part of a take (a long take's first 2 s are a median 7.1 dB over its median)."""
    ride_slew_db_per_s: float = 2.0
    """The fastest the rider's gain changes (a long take's loud start falls about 4 dB within its first tenth)."""
    ride_min_s: float = 16.0
    """A take whose kept span (module docstring) is shorter than this is not ridden: the longest of 200 development
    short takes is 15.7 s. With ride-2 it is read on a chunk's first take only (`ride_decision`)."""
    ride_residual_fall_db: float = 1.5
    """ride-3.3 ("trend" only): the fall over a take's voiced span that the rider leaves, the fall a voice that does not
    fade has (by `trend_fall` on 30 development long texts the made voices spero-f2 and spero-m2 fall a median 1.16 and
    1.82 dB, the house voices 13.16 and 7.16 dB: `reports/join/made-fall-dev-2026-11-18*`). A line that falls by this
    or less leaves the take as it is; one that falls by more is taken down to this fall. Whatever the fall's cause, a
    calm ending by intent too (`docs/join-ride.md`, "What the rider cannot tell")."""
    tail: str = "fixed"
    """How a take's end is kept (module docstring, `TAIL_MODES`): "fixed" or "follow"."""
    tail_above_floor_db: float = 6.0
    """"follow": a 10 ms frame is sound, and followed, when it is this much or more over the take's floor."""
    tail_floor_at_target_dbfs: float = -65.0
    """"follow": and when it is at this level or more as the join serves it, the take brought to `target_lufs` (on
    the take: this plus the take's own integrated loudness less `target_lufs`): a decay into a near silence nobody
    hears is not followed, at whatever level the take was generated."""
    tail_max_s: float = 0.5
    """"follow": the most kept after the last speech, the fade included."""
    tail_fade_s: float = 0.1
    """"follow": the raised-cosine fade at the end, over the room tone kept past the fixed tail's end and the last
    sound frame."""
    punctuation_pauses: bool = False
    """Opt-in punctuation-aware conversational seam pauses (`?`, `!`, `...`, `.`, `;`, `,`, `—`) with subtle
    deterministic micro-jitter (`+-22 ms`) instead of one fixed metronomic pause per boundary type."""
    comfort_floor: bool = False
    """Opt-in matched low-level room-tone fill (`<= -58 dBFS`) during seam pauses instead of digital zero."""

    def __post_init__(self) -> None:
        if self.peak not in PEAK_MODES:
            raise ValueError(f"peak must be one of {', '.join(PEAK_MODES)}, not {self.peak!r}")
        if not (self.limit_lookahead_s > 0 and self.limit_release_s > 0 and self.limit_max_db >= 0):
            raise ValueError("the limiter's look-ahead and release must be positive and its depth not negative")
        if self.ride not in RIDE_MODES:
            raise ValueError(f"ride must be one of {', '.join(RIDE_MODES)}, not {self.ride!r}")
        if not (self.ride_window_s > 0 and self.ride_slew_db_per_s > 0):
            raise ValueError("the rider's window and slew must be positive")
        if not (self.ride_boost_max_db >= 0 and self.ride_cut_max_db >= 0 and self.ride_min_s >= 0):
            raise ValueError("the rider's bounds and its least length must not be negative")
        if not (self.ride_residual_fall_db >= 0 and math.isfinite(self.ride_residual_fall_db)):
            raise ValueError("the fall the rider leaves must be a finite number, not negative")
        if self.ride == "after" and self.tail == "follow":
            raise ValueError("ride-1 rides inside the join, on the take as kept: not with the followed tail")
        if self.tail not in TAIL_MODES:
            raise ValueError(f"tail must be one of {', '.join(TAIL_MODES)}, not {self.tail!r}")
        if self.tail == "follow" and not (
            self.tail_max_s >= self.tail_s and self.tail_fade_s > 0 and self.tail_above_floor_db >= 0
        ):
            raise ValueError("the followed tail keeps at least tail_s, fades for a while, and stays over the floor")

    def public(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target_lufs": self.target_lufs,
            "ceiling_dbtp": self.ceiling_dbtp,
            "lead_s": self.lead_s,
            "tail_s": self.tail_s,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "pauses_s": dict(self.pauses),
        }
        if self.peak != "gain":  # only then, so that earlier run records and their hashes stay as they were
            out["peak"] = self.peak
            out["limit"] = {
                "version": LIMIT_VERSION,
                "lookahead_s": self.limit_lookahead_s,
                "release_s": self.limit_release_s,
                "max_db": self.limit_max_db,
            }
        if self.tail != "fixed":  # likewise: only when it follows
            out["tail"] = {
                "version": TAIL_VERSION,
                "mode": self.tail,
                "above_floor_db": self.tail_above_floor_db,
                "floor_at_target_dbfs": self.tail_floor_at_target_dbfs,
                "max_s": self.tail_max_s,
                "fade_s": self.tail_fade_s,
            }
        if self.punctuation_pauses:
            out["punctuation_pauses"] = True
        if self.comfort_floor:
            out["comfort_floor"] = True
        if self.ride != "off":  # likewise: only when it rides
            shape: dict[str, Any] = (
                {
                    "shape": "theil-sen-mid-falls",
                    "fit_seconds": RIDE_TREND_SECONDS,
                    "take_min_s": RIDE_TAKE_MIN_S,
                    "residual_fall_db": self.ride_residual_fall_db,
                }
                if self.ride == "trend"
                else {"window_s": self.ride_window_s}
            )
            out["ride"] = {
                "version": RIDE_VERSIONS[self.ride],
                "stage": self.ride,
                **shape,
                "boost_max_db": self.ride_boost_max_db,
                "cut_max_db": self.ride_cut_max_db,
                "slew_db_per_s": self.ride_slew_db_per_s,
                "min_s": self.ride_min_s,
            }
        return out


def silence(seconds: float, sample_rate: int) -> Audio:
    return np.zeros(max(0, round(seconds * sample_rate)), dtype=np.float32)


def fade(audio: Audio, sample_rate: int, seconds: float, out_seconds: float | None = None) -> Audio:
    """Raised-cosine fade-in of `seconds` and fade-out of `out_seconds` (`seconds` when not given) at the two ends,
    each shorter for a very short clip."""
    out = np.array(audio, dtype=np.float32, copy=True)
    for length, at_end in ((seconds, False), (seconds if out_seconds is None else out_seconds, True)):
        n = min(round(length * sample_rate), out.size // 4)
        if n > 1:
            ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n))).astype(np.float32)
            if at_end:
                out[-n:] *= ramp[::-1]
            else:
                out[:n] *= ramp
    return out


def tail_threshold(audio: npt.ArrayLike, sample_rate: int, settings: JoinSettings) -> tuple[float, float]:
    """A take's floor (`TAIL_FLOOR_PERCENTILE` of its 10 ms frame levels) and the level a frame must reach to be sound
    with `tail` "follow", both in dBFS of the take as generated: `tail_above_floor_db` over the floor, and at least
    `tail_floor_at_target_dbfs` once the take is brought to `target_lufs` (its own integrated loudness less the
    target, added; a take with no measurable loudness is held to the floor alone)."""
    a = as_mono(audio)
    levels = frame_levels_db(a, sample_rate, TAIL_FRAME_S)
    floor = float(np.percentile(levels, TAIL_FLOOR_PERCENTILE)) if levels.size else -120.0
    loudness = float(integrated_loudness(a, sample_rate)) if a.size else -math.inf
    served = (
        settings.tail_floor_at_target_dbfs + loudness - settings.target_lufs if math.isfinite(loudness) else -math.inf
    )
    return floor, max(floor + settings.tail_above_floor_db, served)


def follow_span(
    audio: npt.ArrayLike, sample_rate: int, speech_end: float, settings: JoinSettings
) -> tuple[float, float]:
    """The end of a take's kept span with `tail` "follow" (module docstring) and its fade, in seconds: (end,
    fade_out). Frames are 10 ms on the sample grid (`frame_samples`), so the times are exact at any rate. From the last
    sound frame (`tail_threshold`) that starts inside the fixed tail's window, the end follows the frames that stay
    sound; the fade starts after the last of them or after the fixed tail's end, whichever is later, and the span ends
    `tail_fade_s` after that, never past `tail_max_s` after the last speech (the cap) or the take's end, and before any
    sound frame that starts after the fade's start (a new sound after the dip is not faded in). The fade is
    `tail_fade_s`, shorter where the span had to end sooner, and never shorter than `fade_s` (where the take ends
    inside the fixed window: as the fixed tail fades). Where the cap ends the span (the following reached it, or the
    fade after the sound would pass it), the fade is `tail_fade_s` ending at the cap, starting no sooner than the fixed
    tail's end."""
    a = as_mono(audio)
    duration = a.size / sample_rate
    fixed_end = min(duration, speech_end + settings.tail_s)
    reach = speech_end + settings.tail_max_s
    cap = min(duration, reach)
    capped = reach < duration  # the cap, not the take's end, is the last the span may keep
    hop = frame_samples(sample_rate, TAIL_FRAME_S)
    levels = frame_levels_db(a, sample_rate, TAIL_FRAME_S)
    _, threshold = tail_threshold(a, sample_rate, settings)
    first = round(speech_end * sample_rate) // hop  # the frame the last speech ends at (the VAD's frames are these)
    stop = min(levels.size, -(-round(fixed_end * sample_rate) // hop))  # frames that start inside the fixed window
    sound = [k for k in range(first, stop) if levels[k] >= threshold]
    sound_end = speech_end
    if sound:
        k, limit = sound[-1], round(cap * sample_rate)
        while k < levels.size and levels[k] >= threshold and (k + 1) * hop <= limit:
            k += 1
        sound_end = max(speech_end, k * hop / sample_rate)
        if capped and k < levels.size and levels[k] >= threshold:  # the sound goes on to the cap: faded out there
            return sound_end, max(settings.fade_s, min(settings.tail_fade_s, sound_end - fixed_end))
    fade_start = max(sound_end, fixed_end)
    end = min(cap, fade_start + settings.tail_fade_s)
    later = [k for k in range(-(-round(fade_start * sample_rate) // hop), levels.size) if k * hop < end * sample_rate]
    if again := [k for k in later if levels[k] >= threshold]:  # a new sound after the dip: the fade stops before it
        end = max(fade_start, again[0] * hop / sample_rate)
    elif capped and end >= cap - 1e-9:  # the fade after the sound would pass the cap: it ends there, as long as ever
        return end, max(settings.fade_s, min(settings.tail_fade_s, end - fixed_end))
    fade_out = max(settings.fade_s, min(settings.tail_fade_s, end - fade_start))
    return end, fade_out


class Kept(NamedTuple):
    """What `trim` keeps of a take (`kept_span`): from `start` to `end`, in seconds of the take; how long the fade at
    its end is, `fade_out` (`fade_s`; with `tail` "follow", `follow_span`'s); and where the fixed tail would have
    ended it, `fixed_end` (`end` itself with "fixed"). What the span keeps past it (`beyond_s`) the joiner takes off the
    pause after the piece, and the take's gain is measured on what the fixed tail keeps (`Joiner.add`). The fade and
    the fixed end are part of the span because they are read on the take itself: where the last speech and the last
    sound end, which a take changed after its span was found (a ridden take) no longer says. A span found on a take
    and handed back to `trim` or `Joiner.add` with a changed take cuts, fades, levels and places that take exactly
    where and as the take it was found on would be."""

    start: float
    end: float
    fade_out: float
    fixed_end: float

    @property
    def beyond_s(self) -> float:
        """How far the span keeps the take past the fixed tail's end: 0 with "fixed"."""
        return max(0.0, self.end - self.fixed_end)


def kept_span(audio: npt.ArrayLike, sample_rate: int, settings: JoinSettings) -> Kept:
    """A take's kept span (`Kept`), as `trim` finds it: from `lead_s` before the energy VAD's first speech to
    `tail_s` after its last ("fixed"; with "follow", `follow_span`), with the end's fade and reach. A take in which the
    VAD finds no speech is kept whole."""
    a = as_mono(audio)
    duration = a.size / sample_rate
    segments = speech_segments(a, sample_rate)
    if not segments:
        return Kept(0.0, duration, settings.fade_s, duration)
    start = max(0.0, segments[0][0] - settings.lead_s)
    fixed_end = min(duration, segments[-1][1] + settings.tail_s)
    if settings.tail == "follow":
        end, fade_out = follow_span(a, sample_rate, segments[-1][1], settings)
        return Kept(start, end, fade_out, fixed_end)
    return Kept(start, fixed_end, settings.fade_s, fixed_end)


def trim(
    audio: npt.ArrayLike,
    sample_rate: int,
    settings: JoinSettings,
    span: tuple[float, float, float, float] | None = None,
) -> tuple[Audio, tuple[float, float]]:
    """The take cut to its kept span (`kept_span`) and faded at both ends, `fade_s` in and the span's `fade_out` out;
    returns it and the (start, end) kept. With `span` (a `Kept`, or its four numbers), that span is kept and faded
    rather than one found on this take: a take changed after its span was found (ridden) is cut and faded as the take
    it was found on."""
    a = as_mono(audio)
    start, end, fade_out, _ = kept_span(a, sample_rate, settings) if span is None else span
    cut = a[round(start * sample_rate) : round(end * sample_rate)]
    return fade(cut, sample_rate, settings.fade_s, fade_out), (start, end)


def _forward_min(x: Gain, size: int) -> Gain:
    """y[i] = min(x[i : i + size]), with 1.0 past the end."""
    out: Gain = minimum_filter1d(x, size, mode="constant", cval=1.0, origin=-(size // 2))
    return out


def limiter_need(audio: npt.ArrayLike, ceiling_dbtp: float, settings: JoinSettings) -> Gain:
    """The gain each sample needs (at most 1), from the signal oversampled as the true-peak meter oversamples it
    (`spero.audio.standardise.true_peak_dbtp`), so that the limiter and the meter agree: per sample, the largest
    magnitude over the oversampled points of the two intervals beside it, against the ceiling, and never below the
    depth cap `limit_max_db`. Step 1 of `limiter_gain`."""
    a = as_mono(audio)
    n = a.size
    if n == 0:
        return np.ones(0, dtype=np.float64)
    up = TRUE_PEAK_OVERSAMPLE
    magnitude = np.abs(resample(a, 1, up)).astype(np.float64)
    interval = magnitude.reshape(n, up).max(axis=1)  # sample n to n + 1
    around = np.maximum(interval, np.concatenate(([0.0], interval[:-1])))
    ceiling = 10.0 ** (ceiling_dbtp / 20.0)
    deepest = 10.0 ** (-settings.limit_max_db / 20.0)
    over = around > ceiling
    need = np.ones(n, dtype=np.float64)
    need[over] = np.maximum(ceiling / around[over], deepest)
    return need


def limiter_gain(audio: npt.ArrayLike, sample_rate: int, ceiling_dbtp: float, settings: JoinSettings) -> Gain:
    """The per-sample gain (at most 1) of the look-ahead true-peak limiter of join v2 (module docstring).

    1. The gain each sample needs (`limiter_need`).
    2. The look-ahead: the least of those over the next `limit_lookahead_s`, then the average of that over the window
       of the same length that ends at each sample. Each sample's gain is then at most what it needs (every term of
       its average looked ahead past it), the reduction is complete at the peak, and its onset is a ramp with no step.
    3. The release: the reduction, in dB, falls at once and recovers as a one-pole decay with time constant
       `limit_release_s` (the largest of every earlier reduction, each decayed by its age).

    Deterministic, numpy and scipy only: no randomness and no threads."""
    need = limiter_need(audio, ceiling_dbtp, settings)
    n = need.size
    if n == 0:
        return need

    look = max(1, round(settings.limit_lookahead_s * sample_rate))
    ahead = _forward_min(np.concatenate((np.ones(look - 1), need)), look)  # index j is sample j - (look - 1)
    # The average of `ahead` over the `look` entries that end at each sample, as 1 minus the average reduction: where
    # no peak is near, every term is exactly 0 and the gain exactly 1.
    sums = np.concatenate(([0.0], np.cumsum(1.0 - ahead)))
    smooth = np.minimum(1.0 - (sums[look : look + n] - sums[:n]) / look, need)

    with np.errstate(divide="ignore"):
        depth = np.maximum(-20.0 * np.log10(smooth), 0.0)
        rate = 1.0 / (settings.limit_release_s * sample_rate)  # -ln of the one-pole's coefficient, per sample
        age = np.arange(n, dtype=np.float64) * rate
        held = np.maximum.accumulate(np.log(depth) + age)  # log(0) is -inf: no reduction asked
    tail = np.exp(held - age)
    tail[tail < LIMIT_FLOOR_DB] = 0.0
    released = np.maximum(tail, depth)  # never less than a sample needs
    gain: Gain = 10.0 ** (-released / 20.0)
    return gain


def ride_curve(
    audio: npt.ArrayLike, sample_rate: int, settings: JoinSettings, *, check_length: bool = True
) -> Gain | None:
    """The rider's per-sample gain on a take (module docstring), or None when it leaves the take alone (shorter than
    `ride_min_s`, unless `check_length` is off because the length was decided elsewhere: ride-2 decides it per chunk;
    less than `RIDE_MIN_VOICED_S` of voiced speech; or no frame to move by `RIDE_FLOOR_DB`).

    1. The voiced frames (`RIDE_RANGE_DB`) and their levels; the target is their median level.
    2. At each voiced frame, the take's level there: the median level of the voiced frames within `ride_window_s`
       centred on it. The gain it asks for is the target less that level, at most `ride_boost_max_db` up and
       `ride_cut_max_db` down.
    3. The slew: over the voiced frames in time order, forward then backward, no gain differs from the one before by
       more than `ride_slew_db_per_s` times the time between them.
    4. Every other frame (pauses, breaths, the take's edges) gets the straight line between the voiced frames either
       side of it (held at the edges), so a pause never gets more than the speech around it and the slew holds
       throughout; samples follow the frames' centres the same way. In dB, then as a gain.

    Deterministic, numpy only."""
    a = as_mono(audio)
    if a.size == 0 or (check_length and a.size < settings.ride_min_s * sample_rate):
        return None
    frame = RIDE_FRAME_S
    levels = frame_levels_db(a, sample_rate, frame)
    voiced = speech_mask(a, sample_rate, VadConfig(frame_s=frame))[: levels.size]
    if not voiced.any():
        return None
    voiced &= _voicing(a, sample_rate, frame)[: voiced.size] >= RIDE_MIN_VOICING
    if not voiced.any():
        return None
    voiced &= levels >= float(np.percentile(levels[voiced], 95)) - RIDE_RANGE_DB
    at = np.flatnonzero(voiced)
    if at.size * frame < RIDE_MIN_VOICED_S:
        return None
    level_at = levels[at]
    target = float(np.median(level_at))
    half = max(1, round(settings.ride_window_s / frame / 2))
    lo = np.searchsorted(at, at - half)
    hi = np.searchsorted(at, at + half, side="right")
    here = np.array([np.median(level_at[i:j]) for i, j in zip(lo, hi, strict=True)])
    want = np.clip(target - here, -settings.ride_cut_max_db, settings.ride_boost_max_db)
    step = settings.ride_slew_db_per_s * frame * np.diff(at)  # the most the gain may move between voiced frames
    for k in range(1, want.size):
        want[k] = min(max(want[k], want[k - 1] - step[k - 1]), want[k - 1] + step[k - 1])
    for k in range(want.size - 2, -1, -1):
        want[k] = min(max(want[k], want[k + 1] - step[k]), want[k + 1] + step[k])
    if float(np.max(np.abs(want))) < RIDE_FLOOR_DB:
        return None
    hop = frame_samples(sample_rate, frame)
    centres = (at + 0.5) * hop
    db = np.interp(np.arange(a.size, dtype=np.float64), centres, want)
    gain: Gain = 10.0 ** (db / 20.0)
    return gain


def theil_sen(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> tuple[float, float]:
    """A straight line by Theil-Sen: the median of the pairwise slopes, the median of what is left as the intercept."""
    i, j = np.triu_indices(x.size, 1)
    slope = float(np.median((y[j] - y[i]) / (x[j] - x[i])))
    return slope, float(np.median(y - slope * x))


def trend_fit(audio: npt.ArrayLike, sample_rate: int) -> tuple[float, float, float, float] | None:
    """The trend rider's line through a take (or a kept span): (slope in dB a second, intercept, the first and the last
    fitted second's centre, in seconds of the input), or None when there is none to fit (less than `RIDE_MIN_VOICED_S`
    of voiced speech, or fewer than `RIDE_TREND_SECONDS` seconds holding `RIDE_TREND_FRAMES` voiced frames). The slope
    is as fitted: a rise is positive. Steps 1 and 2 of `trend_curve`."""
    a = as_mono(audio)
    if a.size == 0:
        return None
    frame = RIDE_FRAME_S
    levels = frame_levels_db(a, sample_rate, frame)
    voiced = speech_mask(a, sample_rate, VadConfig(frame_s=frame))[: levels.size]
    voiced &= _voicing(a, sample_rate, frame)[: voiced.size] >= RIDE_MIN_VOICING
    if not voiced.any():
        return None
    voiced &= levels[: voiced.size] >= float(np.percentile(levels[: voiced.size][voiced], 95)) - RIDE_RANGE_DB
    at = np.flatnonzero(voiced)
    if at.size * frame < RIDE_MIN_VOICED_S:
        return None
    t, y = (at + 0.5) * frame, levels[at]
    seconds = np.floor(t).astype(int)
    xs, ms = [], []
    for second in np.unique(seconds):
        inside = y[seconds == second]
        if inside.size >= RIDE_TREND_FRAMES:
            xs.append(second + 0.5)
            ms.append(float(np.median(inside)))
    if len(xs) < RIDE_TREND_SECONDS:
        return None
    x, m = np.asarray(xs, dtype=np.float64), np.asarray(ms, dtype=np.float64)
    slope, intercept = theil_sen(x, m)
    return slope, intercept, float(x[0]), float(x[-1])


def trend_fall(audio: npt.ArrayLike, sample_rate: int) -> float | None:
    """How far the trend rider's line falls over the voiced span it is fitted on, in dB (a rise is negative), or None
    when there is no line (`trend_fit`). What ride-3.3 compares with the fall it leaves
    (`JoinSettings.ride_residual_fall_db`)."""
    fit = trend_fit(audio, sample_rate)
    if fit is None:
        return None
    slope, _, first, last = fit
    return -slope * (last - first)


def trend_curve(audio: npt.ArrayLike, sample_rate: int, settings: JoinSettings) -> Gain | None:
    """ride-3.3's per-sample gain on a take's kept span (`RIDE3_VERSION`), or None when it leaves the take alone (less
    than `RIDE_MIN_VOICED_S` of voiced speech, fewer than `RIDE_TREND_SECONDS` seconds to fit, a line that falls by
    `settings.ride_residual_fall_db` or less over the voiced span, a rise among those, or no frame to move by
    `RIDE_FLOOR_DB`).

    1. The voiced frames, as `ride_curve` reads them, and the median level of those in each second of the take that
       holds at least `RIDE_TREND_FRAMES` of them.
    2. The trend: a Theil-Sen line through those medians, held at its first and last second's value outside them
       (`trend_fit`). A line that falls by `settings.ride_residual_fall_db` or less from its first second to its last,
       or rises, leaves the take as it is. A line that falls by more is taken as the line that falls by the excess
       alone (its slope scaled by the excess over the fall), so the take keeps that much fall and loses the rest.
    3. The gain asked for is that line at the middle of those seconds less the line at each frame: a fade is cut at the
       start and boosted at the end by as much as the excess, nothing shorter than the line moves it. At most
       `ride_boost_max_db` up and `ride_cut_max_db` down.
    4. Slew-limited to `ride_slew_db_per_s`, forward and back.
    5. Samples follow the frames' centres in a straight line, in dB, then as a gain.

    Deterministic, numpy only."""
    a = as_mono(audio)
    fit = trend_fit(a, sample_rate)
    if fit is None:
        return None
    slope, intercept, first, last = fit
    fall = -slope * (last - first)
    residual = settings.ride_residual_fall_db
    if fall <= residual or fall <= 0.0:
        return None  # ride-3.3: a fall of the residual or less, or a rise, is left alone
    if residual > 0.0:
        slope *= (fall - residual) / fall  # the line that falls by the excess alone: the take keeps `residual` of it
    frame = RIDE_FRAME_S
    slope = min(slope, 0.0)  # falls only (only falls are left here)
    centres = (np.arange(math.ceil(a.size / (frame * sample_rate))) + 0.5) * frame
    level = slope * np.clip(centres, first, last) + intercept
    want = (slope * (first + last) / 2 + intercept) - level
    want = np.clip(want, -settings.ride_cut_max_db, settings.ride_boost_max_db)
    step = settings.ride_slew_db_per_s * frame
    for k in range(1, want.size):
        want[k] = min(max(want[k], want[k - 1] - step), want[k - 1] + step)
    for k in range(want.size - 2, -1, -1):
        want[k] = min(max(want[k], want[k + 1] - step), want[k + 1] + step)
    if float(np.max(np.abs(want))) < RIDE_FLOOR_DB:
        return None
    db = np.interp(np.arange(a.size, dtype=np.float64) / sample_rate, centres, want)
    gain: Gain = 10.0 ** (db / 20.0)
    return gain


def ride_span(audio: npt.ArrayLike, sample_rate: int, settings: JoinSettings) -> tuple[int, int]:
    """The part of a take's kept span the rider reads and rides, as sample indices: from its `start` to its
    `fixed_end` (`kept_span`), what the fixed tail keeps, whatever the tail is set to (module docstring)."""
    kept = kept_span(audio, sample_rate, settings)
    return round(kept.start * sample_rate), round(kept.fixed_end * sample_rate)


def ride_decision(audio: npt.ArrayLike, sample_rate: int, settings: JoinSettings) -> bool:
    """ride-2.1's decision for a chunk, read on its first take: whether its kept span is `ride_min_s` or longer. Every
    take of the chunk, its repairs and its split parts are then ridden, or none of them is."""
    lo, hi = ride_span(audio, sample_rate, settings)
    return hi - lo >= settings.ride_min_s * sample_rate


def round_decision(audios: Sequence[npt.ArrayLike], sample_rate: int, settings: JoinSettings) -> bool:
    """ride-3.1's decision for a chunk, read on its first round's takes: whether the median of their kept spans is
    `ride_min_s` or longer (one long take 0 does not turn the rider on for its chunk's short takes). The chunk's takes
    and its repairs are then ridden, each only from `RIDE_TAKE_MIN_S` (`ride_take`), and its split parts never."""
    spans = [hi - lo for lo, hi in (ride_span(a, sample_rate, settings) for a in audios)]
    return bool(spans) and float(np.median(spans)) >= settings.ride_min_s * sample_rate


def chunk_decision(audios: Sequence[npt.ArrayLike], sample_rate: int, settings: JoinSettings) -> bool:
    """The chunk's decision for the stage that rides before the checks: ride-3.1's on its first round
    (`round_decision`), ride-2.1's on its first take (`ride_decision`)."""
    if settings.ride == "trend":
        return round_decision(audios, sample_rate, settings)
    return ride_decision(audios[0], sample_rate, settings)


def ride_gain(
    audio: npt.ArrayLike, sample_rate: int, settings: JoinSettings, *, ride: bool | None = None
) -> Gain | None:
    """ride-2's gain over a whole take, one value per sample (`ride_take` multiplies the take by it): the rider's curve
    (`ride_curve`) on the part of the take's kept span it rides (`ride_span`), held flat at its first and last value
    outside it. `ride` is the chunk's decision (`ride_decision`); left out, the take decides for itself. None when the
    take is not ridden, or the rider leaves it alone (too little voiced, nothing to move)."""
    mono = as_mono(audio)
    return _span_gain(mono, sample_rate, settings, kept_span(mono, sample_rate, settings), ride)


def _span_gain(mono: Audio, sample_rate: int, settings: JoinSettings, span: Kept, ride: bool | None) -> Gain | None:
    lo, hi = round(span.start * sample_rate), round(span.fixed_end * sample_rate)
    if not (ride if ride is not None else hi - lo >= settings.ride_min_s * sample_rate):
        return None
    if settings.ride == "trend" and hi - lo < RIDE_TAKE_MIN_S * sample_rate:
        return None  # ride-3.1: a short take is never ridden, whatever its chunk decided
    if settings.ride == "trend":
        curve = trend_curve(mono[lo:hi], sample_rate, settings)
    else:
        curve = ride_curve(mono[lo:hi], sample_rate, settings, check_length=False)
    if curve is None:
        return None
    gain = np.empty(mono.size, dtype=np.float64)
    gain[:lo], gain[lo:hi], gain[hi:] = curve[0], curve, curve[-1]
    return gain


def gain_slew_db_per_s(gain: Gain, sample_rate: int) -> float:
    """The fastest a per-sample gain moves, in dB a second."""
    if gain.size < 2:
        return 0.0
    return float(np.max(np.abs(np.diff(20.0 * np.log10(gain)))) * sample_rate)


NOT_RIDDEN: Mapping[str, float | bool] = {
    "rode": False,
    "ride_db_max": 0.0,
    "ride_db_min": 0.0,
    "ride_slew_db_per_s": 0.0,
}
"""What `ride_take` records of a take it leaves alone, besides its own time and the kept span."""


def ride_take(
    audio: npt.ArrayLike, sample_rate: int, settings: JoinSettings, *, ride: bool | None = None
) -> tuple[Audio, dict[str, Any]]:
    """ride-2.1 or ride-3.1 (`RIDE2_VERSION`, `RIDE3_VERSION`, by `settings.ride`): a whole take ridden before the
    checks score it, so they hear what will be served. The take's kept span (`kept_span`, with the tail as set) is found
    on the take as rendered; the rider's curve (`ride_curve`, or `trend_curve` for ride-3.1) is found on the part of it
    the fixed tail keeps (`ride_span`) and held flat over what lies outside it; the take is that gain times the take, as
    float32. `ride` is the chunk's decision (`chunk_decision`); left out, the take decides on its own span. A take not
    ridden, or one the rider leaves alone (too little voiced, nothing to move), is returned as it was, the same array.
    Returns the take and {"rode", "ride_db_max", "ride_db_min", "ride_slew_db_per_s", "ride_s" (the rider's own time),
    "span_s" (the kept span's four numbers, `Kept`: start, end, fade_out, fixed_end, in seconds of the take; the join
    keeps it, `Joiner.add`'s `span`)}."""
    started = time.perf_counter()
    a = np.asarray(audio)
    mono = as_mono(a)
    span = kept_span(mono, sample_rate, settings)
    gain = _span_gain(mono, sample_rate, settings, span, ride)
    if gain is None:
        return a, {**NOT_RIDDEN, "ride_s": round(time.perf_counter() - started, 4), "span_s": list(span)}
    weights = gain if a.ndim == 1 else gain[:, None]
    out = (np.asarray(a, dtype=np.float64) * weights).astype(np.float32)
    db = 20.0 * np.log10(gain)  # held flat outside the span, so its extremes are the curve's
    return out, {
        "rode": True,
        "ride_db_max": round(float(db.max()), 2),
        "ride_db_min": round(float(db.min()), 2),
        "ride_slew_db_per_s": round(gain_slew_db_per_s(gain, sample_rate), 3),
        "ride_s": round(time.perf_counter() - started, 4),
        "span_s": list(span),
    }


def kept_of(info: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """The span a rider's record hands the join (`ride_take`'s "span_s"), as `Joiner.add`'s `span`: its four numbers,
    exact. A record with any other count is refused: an earlier rider's record held the start and the end only."""
    try:
        start, end, fade_out, fixed_end = (float(x) for x in info["span_s"])
    except ValueError:
        raise ValueError(f"a ride record's span_s holds {len(info['span_s'])} numbers, not a Kept's four") from None
    return start, end, fade_out, fixed_end


def level(
    audio: Audio, sample_rate: int, settings: JoinSettings, loudness: float | None = None
) -> tuple[Audio, dict[str, Any]]:
    """The take at `target_lufs`; if its true peak would pass the ceiling, its gain lowered ("gain") or its peaks
    limited ("limit"). A take that needs neither comes out the same in both modes. Returns the take and its event:
    `gain_db` is the gain of the whole take; in "limit" mode the event also has `limited_db_max` (the limiter's deepest
    reduction), `limited_share` (the share of samples it reduces at all) and `limit_passes`. `loudness`, when given,
    is the integrated loudness the gain is set from instead of the take's own (the followed tail's take is levelled
    as the fixed tail's would be: `Joiner.add`)."""
    out, info, _ = level_detail(audio, sample_rate, settings, loudness)
    return out, info


def level_detail(
    audio: Audio, sample_rate: int, settings: JoinSettings, loudness: float | None = None
) -> tuple[Audio, dict[str, Any], Gain | None]:
    """`level`, and the limiter's per-sample gain where it limited (None otherwise): the take is its input times
    10 ** (gain_db / 20) times that gain. When the join rides (`ride` "after", never with the followed tail), the input
    is the take ridden first (`ride_curve`), and the event also has `rode` and the ride's highest and lowest gain
    (`ride_db_max`, `ride_db_min`); a take not ridden comes out exactly as with the rider off. With `ride` "before" or
    "trend" the take was ridden before it was scored (`ride_take`) and is joined as it comes, as with the rider off."""
    if settings.ride != "after":
        return _level_detail(audio, sample_rate, settings, loudness)
    curve = ride_curve(audio, sample_rate, settings)
    if curve is not None:
        weights = curve if np.ndim(audio) == 1 else curve[:, None]
        audio = (np.asarray(audio, dtype=np.float64) * weights).astype(np.float32)
    out, info, limit_curve = _level_detail(audio, sample_rate, settings, loudness)
    db = None if curve is None else 20.0 * np.log10(curve)
    ridden = {
        "rode": curve is not None,
        "ride_db_max": 0.0 if db is None else round(float(db.max()), 2),
        "ride_db_min": 0.0 if db is None else round(float(db.min()), 2),
    }
    return out, {**info, **ridden}, limit_curve


def _level_detail(
    audio: Audio, sample_rate: int, settings: JoinSettings, loudness: float | None = None
) -> tuple[Audio, dict[str, Any], Gain | None]:
    """`level_detail` without the rider: the join as it is with the rider off."""
    if loudness is None:
        loudness = integrated_loudness(audio, sample_rate)
    unlimited = {"limited_db_max": 0.0, "limited_share": 0.0, "limit_passes": 0} if settings.peak == "limit" else {}
    if not math.isfinite(loudness):
        return audio, {"input_lufs": None, "gain_db": 0.0, "peak_limited": False, **unlimited}, None
    gain_db = settings.target_lufs - loudness
    out = (audio * 10.0 ** (gain_db / 20.0)).astype(np.float32)
    peak = true_peak_dbtp(out)
    limited = peak > settings.ceiling_dbtp
    if limited and settings.peak == "limit":
        return _limit(audio, sample_rate, settings, loudness, gain_db, peak)
    if limited:
        gain_db -= peak - settings.ceiling_dbtp
        out = (audio * 10.0 ** (gain_db / 20.0)).astype(np.float32)
    info = {"input_lufs": round(loudness, 2), "gain_db": round(gain_db, 2), "peak_limited": bool(limited), **unlimited}
    return out, info, None


def _limit(
    audio: Audio, sample_rate: int, settings: JoinSettings, loudness: float, gain_db: float, peak: float
) -> tuple[Audio, dict[str, Any], Gain]:
    """`level` in "limit" mode for a take whose true peak at the target (`peak`, at `gain_db`) passes the ceiling."""
    ceiling = settings.ceiling_dbtp
    aim = ceiling - LIMIT_HEADROOM_DB
    passes = 0
    while True:
        passes += 1
        excess = max(0.0, peak - aim - settings.limit_max_db)  # beyond the depth cap: off the whole take, as in v1
        take_db = gain_db - excess
        scaled = (audio * 10.0 ** (take_db / 20.0)).astype(np.float32)
        curve = limiter_gain(scaled, sample_rate, aim, settings)
        # A (samples, channels) take, which "gain" mode takes too: the meter reads its mix, and so does the limiter.
        weights = curve if scaled.ndim == 1 else curve[:, None]
        out = (scaled.astype(np.float64) * weights).astype(np.float32)
        after = true_peak_dbtp(out)
        if after <= ceiling or passes == LIMIT_PASSES:
            break
        aim -= after - ceiling + LIMIT_RETRY_DB
    margin = 0.001
    while after > ceiling:  # still over after the last pass: the remainder comes off the whole take
        if margin > 1.0:
            raise RuntimeError(f"the limiter could not bring a take under {ceiling} dBTP")
        step = after - ceiling + margin
        take_db -= step
        out = (out.astype(np.float64) * 10.0 ** (-step / 20.0)).astype(np.float32)
        after = true_peak_dbtp(out)
        margin *= 2.0
    info = {
        "input_lufs": round(loudness, 2),
        "gain_db": round(take_db, 2),
        "peak_limited": True,
        "limited_db_max": round(max(0.0, float(-20.0 * np.log10(curve.min()))), 2),
        "limited_share": round(float(np.mean(curve < 1.0)), 4),
        "limit_passes": passes,
    }
    return out, info, curve


def punctuation_pause_s(boundary: str, text: str, settings: JoinSettings) -> float:
    """Pause after a chunk: fixed table by default, or punctuation-aware conversational timing with deterministic
    micro-jitter when `settings.punctuation_pauses=True`."""
    if boundary == "end":
        return 0.0
    base = float(settings.pauses.get(boundary, PAUSES_S["sentence"]))
    if not settings.punctuation_pauses:
        return base
    stripped = text.strip().rstrip("\"'\u201d\u2019)]")
    if boundary == "paragraph":
        target = max(base, 0.78)
    elif stripped.endswith("..."):
        target = PUNCTUATION_PAUSES_S["..."]
    elif stripped and stripped[-1] in PUNCTUATION_PAUSES_S:
        target = PUNCTUATION_PAUSES_S[stripped[-1]]
    else:
        target = base
    if stripped and target >= 0.12:
        digest = hashlib.sha256(f"{boundary}|{stripped}".encode()).digest()
        unit = (int.from_bytes(digest[:4], "little") / 0xFFFFFFFF) * 2.0 - 1.0
        target = max(0.06, target + unit * PAUSE_JITTER_S)
    return round(float(target), 4)


def comfort_pause(duration_s: float, sample_rate: int, reference: Audio) -> Audio:
    """Matched low-level room-tone pause (`<= -58 dBFS`) with smooth raised-cosine edges instead of digital zero."""
    n = round(max(0.0, duration_s) * sample_rate)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    ref = as_mono(reference)
    # Estimate the speaker's quietest 10 ms frame RMS, strictly bounded to subtle comfort room tone
    frame_n = max(1, round(0.01 * sample_rate))
    amp = 2.5e-4
    if ref.size >= frame_n * 4:
        blocks = ref[: (ref.size // frame_n) * frame_n].reshape(-1, frame_n)
        rms = np.sqrt(np.mean(blocks.astype(np.float64) ** 2, axis=1))
        quiet = float(np.percentile(rms, 10))
        if math.isfinite(quiet) and quiet > 0.0:
            amp = min(COMFORT_FLOOR_MAX_AMP, max(8e-5, quiet * 0.45))
    seed = int.from_bytes(hashlib.sha256(f"comfort:{n}:{sample_rate}".encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n).astype(np.float64)
    # Gentle low-pass (one-pole) so room tone sounds warm rather than hissy white noise
    warm = np.empty_like(white)
    acc = 0.0
    for i in range(n):
        acc = 0.72 * acc + 0.28 * white[i]
        warm[i] = acc
    std = float(np.std(warm))
    if std > 1e-12:
        warm = warm * (amp / std)
    out = np.clip(warm, -COMFORT_FLOOR_MAX_AMP, COMFORT_FLOOR_MAX_AMP).astype(np.float32)
    edge = min(n // 2, round(0.015 * sample_rate))
    if edge > 1:
        ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, edge)))).astype(np.float32)
        out[:edge] *= ramp
        out[-edge:] *= ramp[::-1]
    return out


class Joiner:
    """Builds the output chunk by chunk (module docstring)."""

    def __init__(self, sample_rate: int, settings: JoinSettings | None = None) -> None:
        self.sample_rate = sample_rate
        self.settings = settings or JoinSettings()
        self._parts: list[Audio] = [silence(self.settings.start_s, sample_rate)]
        self.events: list[dict[str, Any]] = []

    @property
    def duration_s(self) -> float:
        return sum(p.size for p in self._parts) / self.sample_rate

    def add(
        self,
        audio: npt.ArrayLike,
        boundary: str,
        *,
        label: str = "",
        span: tuple[float, float, float, float] | None = None,
        text: str = "",
    ) -> Audio:
        """Append one take and the pause after it; returns what was appended (for streaming). With `span` (`Kept`),
        the take is cut and faded as that span says (`trim`), not as found on it: the riders before the checks hand the
        span each take was found to have before it was ridden (`ride_take`). What the span keeps past the fixed
        tail's end (`Kept.beyond_s`) is taken off the pause, so the next piece starts where it would with the fixed
        tail."""
        kept = kept_span(audio, self.sample_rate, self.settings) if span is None else Kept(*span)
        trimmed, (start, end) = trim(audio, self.sample_rate, self.settings, kept)
        if kept.beyond_s > 0:  # levelled as the fixed tail's take: its loudness without what the followed tail adds
            fixed = Kept(kept.start, kept.fixed_end, self.settings.fade_s, kept.fixed_end)
            loudness = integrated_loudness(trim(audio, self.sample_rate, self.settings, fixed)[0], self.sample_rate)
            levelled, info = level(trimmed, self.sample_rate, self.settings, loudness)
        else:  # the default path, called as it always was
            levelled, info = level(trimmed, self.sample_rate, self.settings)
        pause = punctuation_pause_s(boundary, text, self.settings)
        if kept.beyond_s > 0:
            pause = max(0.0, pause - kept.beyond_s)
        gap = (
            comfort_pause(pause, self.sample_rate, levelled)
            if (self.settings.comfort_floor and pause > 0.0)
            else silence(pause, self.sample_rate)
        )
        segment = np.concatenate([levelled, gap])
        self.events.append(
            {
                "label": label,
                "at_s": round(self.duration_s, 3),
                "kept_s": [round(start, 3), round(end, 3)],
                "pause_after_s": pause,
                **info,
            }
        )
        self._parts.append(segment)
        return segment

    def finish(self) -> Audio:
        self._parts.append(silence(self.settings.end_s, self.sample_rate))
        out = np.concatenate(self._parts).astype(np.float32)
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.999:  # never clip on write: the ceiling should prevent this, but a guard costs nothing
            out *= 0.999 / peak
        return out
