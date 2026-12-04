"""The renderer: chunk, render ahead, score every candidate, choose, repair, join (docs/renderer-v0.md).

For one text and one voice:

1. **Chunk** the text (`spero.renderer.text`). A text up to `max_chars` is one chunk.
2. **Render ahead.** Every chunk's N candidates are queued at once: the first chunk alone in the first call, the rest
   packed into calls of up to the base's batch limits (`max_batch` texts, `max_batch_chars` characters). Each call has
   its own seed (the job seed plus the call's index in the job), so a whole render is reproducible from its text,
   options and seed; candidate k of a chunk is copy k of that chunk in its call (`slot`).
3. **Score** each chunk's candidates with D-sel as soon as its call returns, while later calls render.
4. **Choose** (`spero.renderer.search`): hard-defective candidates are rejected; among clean ones the fewest soft flags
   win, then seed order. W-0 replaces that rule among clean candidates only when switched on.
5. **Repair** a chunk whose every candidate is hard-defective: `repair_n` more seeds (queued ahead of render-ahead
   work), then a split at its clause boundary with N candidates per part, then give up and keep the least-bad take,
   with a warning.
6. **Join** (`spero.renderer.join`): trim, loudness-match and pause, chunk by chunk; `on_chunk` receives each finished
   chunk as soon as it is joined, so a long text streams.
7. **Check** the joined output with D-sel once more, for the report (a seam can add a pause or a level jump).

With the join's rider before the checks (`Options.join.ride` "trend", ride-3.3, or "before", ride-2.1:
`spero.renderer.join.ride_take`), a chunk's takes are ridden just before D-sel scores them, so the checks hear what
would be served. Whether a chunk is ridden is decided once, on its first round (`spero.renderer.join.chunk_decision`:
ride-3.3 on the median kept span of the round's takes, ride-2.1 on take 0), and its other takes and its repairs follow
that decision, so no ridden take is weighed against one left alone; ride-3.3 leaves a take under 12 s alone whatever
the chunk decided, and rides no split part (ride-2.1 rides them as its chunk decided). The chosen
take reaches the join ridden, with the span it was ridden on, which the join keeps; it is not ridden again. Each ridden
take keeps its unridden self beside it (`Take.extra["unridden"]`, for a record; never served). The report's candidates
say what the rider did to each, and its timings hold the rider's time (`ride_s`). Without it nothing here changes.

`Options.stop_early` is for serving: take 0 is scored alone, and when nothing later in seed order could beat it
(`spero.renderer.search.unbeatable`) the others are not scored, so the same take is chosen from fewer reports. Anything
that reads every take's flags (`measure`, `render_check`) leaves it off.

An `identity` guard (`spero.renderer.identity`, off unless one is passed) adds a check to each report as it is made,
before `stop_early` asks whether take 0 can be beaten: a take far from its voice is hard like any other hard take.
Without one, every report is D-sel's alone, as it always was.

The report holds every candidate's flags, the chosen seed and slot, the repair path and the timings.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from spero_tts.judges.defects import DefectReport
from spero_tts.renderer.backend import AHEAD_PRIORITY, REPAIR_PRIORITY, Backend, RenderBatch
from spero_tts.renderer.join import RIDE_BEFORE, Joiner, JoinSettings, chunk_decision, kept_of, ride_take
from spero_tts.renderer.scoring import W0, W0_OFF_REASON, W0_ON_NOTE, DefectScorer
from spero_tts.renderer.search import Take, badness, choose, least_bad, unbeatable
from spero_tts.renderer.text import SERVED_MAX_CHARS, Boundary, Chunk, chunk_text, paragraphs, split_at_clause

IdentityGuard = Any


def counted(_reports: Any) -> dict[str, int]:
    return {}


def only_identity(_report: Any) -> bool:
    return False


Audio = npt.NDArray[np.float32]
ChunkCallback = Callable[[int, Audio, int], None]

RENDERER_VERSION = "v0"
IDENTITY_GUARD_VERSION = "identity-guard-3"
"""The identity guard's behaviour this engine applies, as its own literal: the worker starts with the guard on only when
it equals `spero.renderer.identity.GUARD_VERSION` (a copy of another tree's engine would not)."""
STATUSES = ("clean", "more-seeds", "split", "gave-up")
RIDE_STAGES = RIDE_BEFORE
"""The rider stages this engine runs itself (`JoinSettings.ride`): ride-2.1 and ride-3 ride before scoring here. The
worker refuses to start with a stage the engine it loaded does not run (`spero.serve.worker.main`), so a partial copy
of the code cannot accept the switch and ride nothing."""


@dataclass(frozen=True, slots=True)
class Options:
    n: int = 6
    """Candidates per chunk."""
    repair_n: int | None = None
    """Extra candidates when every one is hard-defective (default: n)."""
    seed: int = 0
    max_chars: int = SERVED_MAX_CHARS
    use_w0: bool = False
    repair: bool = True
    split: bool = True
    mode: str | None = None
    """A clone mode of the variant; None is its main mode (reference-only for both v0 bases)."""
    final_check: bool = True
    stop_early: bool = False
    """Score the other takes only when take 0 can be beaten (module docstring). The choice stays the same."""
    first_sentence_alone: bool | None = None
    """Chunk 0 as first sentence alone: None means streaming-aware (True when streaming or calling `start()` directly,
    False in non-streaming `render()`)."""
    balanced_chunks: bool = False
    """Use DP-balanced chunk packing to equalize chunk lengths and avoid tiny tail orphans."""
    spoken_budget: int | None = None
    """Optional expanded character limit for normalised text so written-to-spoken expansion avoids needless splits."""
    adaptive_takes: bool = False
    """Risk-routed initial take count: start with N=1 or N=2 on low-risk short plain text, escalating to `n` only if
    every initial take is flagged."""
    prosody_rerank: bool = False
    """Zero-MOS objective prosody tie-breaker among equally clean takes (`spero.judges.prosody.analyse_prosody`:
    punctuation-aligned pauses, question/statement toning, conversational nPVI rhythm, and energy arc)."""
    join: JoinSettings = field(default_factory=JoinSettings)

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("n must be at least 1")
        if self.repair_n is not None and self.repair_n < 1:
            raise ValueError("repair_n must be at least 1")
        if self.spoken_budget is not None and self.spoken_budget < 40:
            raise ValueError("spoken_budget must be at least 40")
        if self.stop_early and self.use_w0:
            raise ValueError("stop_early decides without W-0: its utilities compare every clean take")
        if self.stop_early and self.prosody_rerank:
            raise ValueError("stop_early cannot be combined with prosody_rerank: prosody compares every clean take")

    @property
    def extra(self) -> int:
        return self.repair_n if self.repair_n is not None else self.n

    def public(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "repair_n": self.extra,
            "seed": self.seed,
            "max_chars": self.max_chars,
            "use_w0": self.use_w0,
            "repair": self.repair,
            "split": self.split,
            "mode": self.mode,
            "final_check": self.final_check,
            "join": self.join.public(),
            **({"stop_early": True} if self.stop_early else {}),  # earlier renders' options stay comparable
            **({"first_sentence_alone": self.first_sentence_alone} if self.first_sentence_alone is not None else {}),
            **({"balanced_chunks": True} if self.balanced_chunks else {}),
            **({"spoken_budget": self.spoken_budget} if self.spoken_budget is not None else {}),
            **({"adaptive_takes": True} if self.adaptive_takes else {}),
            **({"prosody_rerank": True} if self.prosody_rerank else {}),
        }


@dataclass(slots=True)
class _Call:
    index: int
    seed: int
    future: Future[RenderBatch]
    pieces: list[tuple[str, str, int, int]]
    """(piece key, text, offset in the batch, copies)."""
    round: int
    submitted_at: float


@dataclass(slots=True)
class ChunkOutcome:
    chunk: Chunk
    status: str
    takes: list[Take]
    """Every take of the whole chunk (rounds 0 and 1)."""
    chosen: list[Take]
    """The take(s) joined: one, or one per split part."""
    parts: list[tuple[str, Boundary, list[Take]]] = field(default_factory=list)
    """For a split: (text, boundary after it, its takes)."""
    warning: str | None = None
    timings: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class Job:
    text: str
    voice: str
    options: Options
    chunks: list[Chunk]
    started: float
    calls: list[_Call] = field(default_factory=list)
    initial: dict[int, tuple[_Call, int]] = field(default_factory=dict)
    """Chunk index -> its first call and its offset in that call's batch."""
    ridden: dict[int, bool] = field(default_factory=dict)
    """ride-2: chunk index -> whether its takes are ridden, decided on its first take (module docstring)."""


@dataclass(slots=True)
class Result:
    audio: Audio
    sample_rate: int
    report: dict[str, Any]
    outcomes: list[ChunkOutcome]


_RISK_WILDCARDS = re.compile(
    r"\d|[$€£¥%@#&*/+=<>~^|\\°µ_`\[\]{}]|\b[A-Z]{2,}\b|\b[A-Za-z]\.[A-Za-z]\."
    r"|\b(?:Dr|Mr|Mrs|Ms|St|Sr|Jr|Co|Ch|Prof|Mt|Ft|vs|etc)\."
)
_NON_PLAIN_CHARS = re.compile(r"[^\x20-\x7e\u2018\u2019\u201c\u201d\u2013\u2014\u2026]")


def adaptive_take_count(text: str, max_n: int) -> int:
    """Deterministic risk router for `Options.adaptive_takes`: low-risk short plain prose starts at N=1 (<=160 chars)
    or N=2 (<=320 chars); chunks with wildcards (digits, symbols, acronyms, abbreviations, non-ASCII) or >320 chars
    start at the full `max_n`."""
    if max_n <= 1:
        return max(1, max_n)
    stripped = text.strip()
    if len(stripped) > 320 or _RISK_WILDCARDS.search(stripped) or _NON_PLAIN_CHARS.search(stripped):
        return max_n
    if len(stripped) <= 160:
        return min(1, max_n)
    return min(2, max_n)


def pack_calls(
    chunks: Sequence[Chunk],
    n: int,
    max_batch: int,
    max_batch_chars: int | None,
    *,
    counts: Sequence[int] | None = None,
) -> list[list[int]]:
    """Chunk indices per initial call: the first chunk alone (the first audio comes back sooner), then as many
    chunks per call as fit `max_batch` texts and `max_batch_chars` characters, in order."""
    if not chunks:
        return []
    groups: list[list[int]] = [[chunks[0].index]]
    current: list[int] = []
    items = chars = 0
    for chunk in chunks[1:]:
        copies = n if counts is None else counts[chunk.index]
        size, length = copies, copies * len(chunk.text)
        too_many = items + size > max_batch
        too_long = max_batch_chars is not None and chars + length > max_batch_chars
        if current and (too_many or too_long):
            groups.append(current)
            current, items, chars = [], 0, 0
        current.append(chunk.index)
        items += size
        chars += length
    if current:
        groups.append(current)
    return groups


def _loop_totals(calls: Sequence[_Call]) -> dict[str, int] | None:
    """What the fast generation loop did across a job's calls; None for a variant without it."""
    totals: dict[str, int] = {}
    for call in calls:
        if call.future.done() and not call.future.cancelled() and not call.future.exception():
            for name, count in (call.future.result().loop or {}).items():
                totals[name] = totals.get(name, 0) + count
    return totals or None


def _summary(take: Take) -> dict[str, Any]:
    """A candidate in the report: its summary, and with ride-2 what the rider did to it before it was scored."""
    ride = take.extra.get("ride")
    return take.summary() if ride is None else {**take.summary(), "ride": ride}


def _ridden_extra(info: dict[str, Any], raw: Audio, decided: bool) -> dict[str, Any]:
    """A ride-2 take's extras: what the rider did (`ride`, reported); in a ridden chunk the span the join keeps
    (`span`, exact: the four numbers of the `Kept` found on the take before it was ridden) and, when the rider moved
    it, the take as rendered (`unridden`, for a record, never served)."""
    out: dict[str, Any] = {"ride": info}
    if decided:
        out["span"] = kept_of(info)
        if info["rode"]:
            out["unridden"] = raw
    return out


def _rides(outcomes: Sequence[ChunkOutcome]) -> list[dict[str, Any]]:
    """What ride-2's rider did to every take it rode before scoring, across a job (none without ride-2)."""
    takes = [t for o in outcomes for t in [*o.takes, *(t for p in o.parts for t in p[2])]]
    return [t.extra["ride"] for t in takes if "ride" in t.extra]


def _span(take: Take) -> dict[str, Any]:
    """The join's `span` for a take of a ridden chunk (ride-2 keeps the span it rode); nothing otherwise."""
    span = take.extra.get("span")
    return {} if span is None else {"span": span}


def _defect_summary(report: DefectReport) -> dict[str, Any]:
    from spero_tts.judges.defects import Level

    return {
        "defect": report.defect,
        "hard_flags": list(report.hard_flags),
        "soft_flags": [c.name for c in report.checks if c.level is Level.SOFT],
        "wer": round(report.wer, 4),
        "cer": round(report.cer, 4),
        "transcript": report.transcript,
        "longest_pause_s": round(report.longest_pause_s, 3),
        "max_level_jump_db": round(report.max_level_jump_db, 2),
        "worst_window": round(report.worst_window_score, 4),
        "thresholds": report.thresholds_version,
    }


class Engine:
    """One base (a backend) and one defect scorer; renders any number of texts."""

    def __init__(
        self, backend: Backend, scorer: DefectScorer, *, w0: W0 | None = None, identity: IdentityGuard | None = None
    ) -> None:
        self.backend = backend
        self.scorer = scorer
        self.w0 = w0
        self.identity = identity

    # --- submission ----------------------------------------------------------------------------------------------

    def _submit(self, job: Job, pieces: list[tuple[str, str, int]], round_: int, priority: int) -> _Call:
        """Queue one call rendering `copies` of each (key, text, copies)."""
        index = len(job.calls)
        seed = job.options.seed + index
        texts: list[str] = []
        laid: list[tuple[str, str, int, int]] = []
        for key, text, copies in pieces:
            laid.append((key, text, len(texts), copies))
            texts.extend([text] * copies)
        future = self.backend.submit(job.voice, texts, seed, priority=priority, mode=job.options.mode)
        call = _Call(index, seed, future, laid, round_, time.perf_counter())
        job.calls.append(call)
        return call

    def start(self, text: str, voice: str, options: Options | None = None, *, streaming: bool = True) -> Job:
        """Chunk the text and queue every chunk's initial candidates (render-ahead). Returns at once."""
        options = options or Options()
        alone = streaming if options.first_sentence_alone is None else options.first_sentence_alone
        chunks = chunk_text(
            text,
            options.max_chars,
            first_sentence_alone=alone,
            balanced=options.balanced_chunks,
            spoken_budget=options.spoken_budget,
        )
        job = Job(text=text, voice=voice, options=options, chunks=chunks, started=time.perf_counter())
        info = self.backend.info
        counts = [adaptive_take_count(c.text, options.n) for c in chunks] if options.adaptive_takes else None
        for group in pack_calls(chunks, options.n, info.max_batch, info.max_batch_chars, counts=counts):
            pieces = [(f"c{i}", chunks[i].text, options.n if counts is None else counts[i]) for i in group]
            call = self._submit(job, pieces, 0, AHEAD_PRIORITY)
            for key, _text, offset, _copies in call.pieces:
                job.initial[int(key[1:])] = (call, offset)
        return job

    # --- scoring and choosing -------------------------------------------------------------------------------------

    def _score(
        self, audios: Sequence[Audio], rate: int, text: str, stop_early: bool, voice: str | None = None
    ) -> list[DefectReport]:
        """Reports for `audios` in order; with `stop_early`, a prefix when the first is unbeatable. A round only runs
        when every earlier take was hard-defective, so an unbeatable first take is first among all that are clean.
        With the identity guard, each report carries its identity check before that question is asked."""
        if self.identity is not None and voice is not None:
            return self._score_guarded(audios, rate, text, stop_early, voice, self.identity)
        if not stop_early or len(audios) < 2:
            return self.scorer.score(audios, rate, text)
        first = self.scorer.score(audios[:1], rate, text)
        return first if unbeatable(first[0]) else [*first, *self.scorer.score(audios[1:], rate, text)]

    def _score_ridden(
        self,
        audios: Sequence[Audio],
        rate: int,
        text: str,
        stop_early: bool,
        settings: JoinSettings,
        decided: bool,
        voice: str | None = None,
    ) -> tuple[list[DefectReport], list[Audio], list[dict[str, Any]]]:
        """`_score` on the takes as ride-2.1 or ride-3 rides them (`JoinSettings.ride` "before" or "trend",
        `ride_take`, with the chunk's decision `decided`): each take is ridden just before it is scored, so with
        `stop_early` a take that is never scored is never ridden either. With the identity guard each report carries
        its identity check on the take as scored (ridden), as `_score_guarded` does on a take left as rendered, before
        the unbeatable question is asked. Returns the reports, the takes as scored and what the rider did to each."""
        ridden: list[Audio] = []
        rides: list[dict[str, Any]] = []
        guard = self.identity if voice is not None else None

        def ride(upto: int) -> None:
            for audio in audios[len(ridden) : upto]:
                out, info = ride_take(audio, rate, settings, ride=decided)
                ridden.append(out)
                rides.append(info)

        def score(part: Sequence[Audio]) -> list[DefectReport]:
            reports = self.scorer.score(part, rate, text)
            if guard is None:
                return reports
            assert voice is not None
            return guard.apply(reports, part, rate, voice)

        if not stop_early or len(audios) < 2:
            ride(len(audios))
            return score(ridden), ridden, rides
        ride(1)
        first = score(ridden[:1])
        if unbeatable(first[0]):
            return first, ridden, rides
        ride(len(audios))
        return [*first, *score(ridden[1:])], ridden, rides

    def _score_guarded(
        self, audios: Sequence[Audio], rate: int, text: str, stop_early: bool, voice: str, guard: IdentityGuard
    ) -> list[DefectReport]:
        def score(part: Sequence[Audio]) -> list[DefectReport]:
            return guard.apply(self.scorer.score(part, rate, text), part, rate, voice)

        if not stop_early or len(audios) < 2:
            return score(audios)
        first = score(audios[:1])
        return first if unbeatable(first[0]) else [*first, *score(audios[1:])]

    def _collect(self, job: Job, call: _Call, key: str, order_start: int) -> tuple[list[Take], float, float]:
        """Wait for a call, score one piece's copies; returns the takes, seconds waited and seconds scoring (with
        ride-2, the rider's time is in it, and each take's own is in its `extra["ride"]`)."""
        waited = time.perf_counter()
        batch = call.future.result()
        waited = time.perf_counter() - waited
        piece = next(p for p in call.pieces if p[0] == key)
        _, text, offset, copies = piece
        audios = batch.audios[offset : offset + copies]
        raw = list(audios)
        rides: list[dict[str, Any]] | None = None
        decided = False
        started = time.perf_counter()
        if job.options.join.ride in RIDE_BEFORE:
            name = key[1:]
            chunk = int(name.rstrip("ab"))  # "c3", or a split part's "c3a" / "c3b": the chunk's decision holds
            if chunk not in job.ridden:  # the chunk's first takes, round 0 (module docstring)
                job.ridden[chunk] = chunk_decision(raw, batch.sample_rate, job.options.join)
            part = name != name.rstrip("ab")
            decided = job.ridden[chunk] and not (part and job.options.join.ride == "trend")  # ride-3.3 rides no part
            reports, audios, rides = self._score_ridden(
                audios, batch.sample_rate, text, job.options.stop_early, job.options.join, decided, job.voice
            )
        else:
            reports = self._score(audios, batch.sample_rate, text, job.options.stop_early, job.voice)
        scored = time.perf_counter() - started
        takes = [
            Take(
                piece=key,
                text=text,
                round=call.round,
                request=call.index,
                seed=call.seed,
                slot=slot,
                order=order_start + slot,
                audio=audio,
                sample_rate=batch.sample_rate,
                report=report,
                extra={"render_s": round(batch.render_s, 3), "queued_s": round(batch.queued_s, 3)}
                | ({} if rides is None else _ridden_extra(rides[slot], raw[slot], decided)),
            )
            for slot, (audio, report) in enumerate(zip(audios[: len(reports)], reports, strict=True))
        ]
        return takes, waited, scored

    def _utilities(self, takes: list[Take], job: Job) -> float:
        """W-0 utilities over the clean takes (when switched on); returns the seconds it took."""
        if not (job.options.use_w0 and self.w0 is not None):
            return 0.0
        clean = [t for t in takes if not t.hard]
        if len(clean) < 2:
            return 0.0
        started = time.perf_counter()
        for take, utility in zip(clean, self.w0.utilities([t.audio for t in clean], clean[0].sample_rate), strict=True):
            take.utility = utility
        return time.perf_counter() - started

    def _prosody_scores(self, takes: list[Take], job: Job) -> float:
        """Zero-MOS physical prosody scores over clean takes when `job.options.prosody_rerank=True`."""
        if not job.options.prosody_rerank:
            return 0.0
        clean = [t for t in takes if not t.hard]
        if len(clean) < 2:
            return 0.0
        pending = [t for t in clean if math.isnan(t.prosody_score)]
        if not pending:
            return 0.0
        from spero_tts.judges.prosody import analyse_prosody

        def _score_one(take: Take) -> tuple[float, dict[str, Any] | None]:
            try:
                rep = analyse_prosody(
                    take.audio,
                    take.sample_rate,
                    take.text,
                    alignment=getattr(take.report, "_alignment", None),
                )
                return rep.naturalness_score, rep.summary()
            except Exception:
                return 0.5, None

        started = time.perf_counter()
        if len(pending) == 1:
            results = [_score_one(pending[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(6, len(pending)), thread_name_prefix="prosody") as pool:
                results = list(pool.map(_score_one, pending))
        for take, (score_val, summary) in zip(pending, results, strict=True):
            take.prosody_score = score_val
            if summary is not None:
                take.extra["prosody"] = summary
        return time.perf_counter() - started

    def _pick(self, takes: list[Take], job: Job) -> Take | None:
        """The chosen clean take, or None when every take is hard-defective."""
        if all(t.hard for t in takes):
            return None
        self._prosody_scores(takes, job)
        return takes[
            choose(
                takes,
                use_w=job.options.use_w0 and self.w0 is not None,
                use_prosody=job.options.prosody_rerank,
            )
        ]

    def _settle(self, job: Job, chunk: Chunk) -> ChunkOutcome:
        options = job.options
        key = f"c{chunk.index}"
        timings = {"wait_s": 0.0, "score_s": 0.0, "w0_s": 0.0, "repair_s": 0.0}
        call, _offset = job.initial[chunk.index]
        takes, waited, scored = self._collect(job, call, key, 0)
        timings["wait_s"] += waited
        timings["score_s"] += scored
        if options.adaptive_takes and len(takes) < options.n and all(t.hard or t.soft_flags for t in takes):
            # Escalate from low-risk N=1/N=2 to the full round-0 budget `options.n` when every initial take was flagged.
            escalate = self._submit(job, [(key, chunk.text, options.n - len(takes))], 0, REPAIR_PRIORITY)
            more_takes, e_waited, e_scored = self._collect(job, escalate, key, len(takes))
            takes += more_takes
            timings["wait_s"] += e_waited
            timings["score_s"] += e_scored
        timings["w0_s"] += self._utilities(takes, job)
        if (pick := self._pick(takes, job)) is not None:
            return ChunkOutcome(chunk, "clean", takes, [pick], timings=timings)
        if not options.repair:
            lb = takes[least_bad(takes)]
            warning = f"chunk {chunk.index}: every candidate is hard-defective and repair is off; kept the least-bad"
            return ChunkOutcome(chunk, "gave-up", takes, [lb], warning=warning, timings=timings)

        repair_started = time.perf_counter()
        more = self._submit(job, [(key, chunk.text, options.extra)], 1, REPAIR_PRIORITY)
        extra, waited, scored = self._collect(job, more, key, len(takes))
        takes += extra
        timings["score_s"] += scored
        timings["w0_s"] += self._utilities(takes, job)
        if (pick := self._pick(takes, job)) is not None:
            timings["repair_s"] = time.perf_counter() - repair_started
            return ChunkOutcome(chunk, "more-seeds", takes, [pick], timings=timings)

        whole = takes[least_bad(takes)]
        split = split_at_clause(chunk.text) if options.split else None
        if split is None:
            timings["repair_s"] = time.perf_counter() - repair_started
            why = "no clause boundary to split at" if options.split else "splitting is off"
            warning = (
                f"chunk {chunk.index}: all {len(takes)} candidates are hard-defective ({why}); kept the least-bad "
                f"({', '.join(whole.hard_flags)})"
            )
            return ChunkOutcome(chunk, "gave-up", takes, [whole], warning=warning, timings=timings)

        first, second, between = split
        part_call = self._submit(
            job, [(f"{key}a", first, options.n), (f"{key}b", second, options.n)], 2, REPAIR_PRIORITY
        )
        parts: list[tuple[str, Boundary, list[Take]]] = []
        chosen: list[Take] = []
        for part_key, text, boundary in ((f"{key}a", first, between), (f"{key}b", second, chunk.boundary)):
            part_takes, _, scored = self._collect(job, part_call, part_key, 0)
            timings["score_s"] += scored
            timings["w0_s"] += self._utilities(part_takes, job)
            pick = self._pick(part_takes, job)
            chosen.append(pick if pick is not None else part_takes[least_bad(part_takes)])
            parts.append((text, boundary, part_takes))
        timings["repair_s"] = time.perf_counter() - repair_started
        if not any(t.hard for t in chosen):
            return ChunkOutcome(chunk, "split", takes, chosen, parts=parts, timings=timings)
        use_split = badness(chosen) < badness([whole])
        kept = chosen if use_split else [whole]
        flags = sorted({f for t in kept for f in t.hard_flags})
        warning = (
            f"chunk {chunk.index}: no clean candidate after {len(takes)} takes and a clause split; kept the least-bad "
            f"{'split' if use_split else 'whole take'} ({', '.join(flags)})"
        )
        return ChunkOutcome(chunk, "gave-up", takes, kept, parts=parts, warning=warning, timings=timings)

    # --- the whole job ----------------------------------------------------------------------------------------------

    def finish(self, job: Job, on_chunk: ChunkCallback | None = None) -> Result:
        """Settle every chunk in order, joining and streaming each, then check and report."""
        info = self.backend.info
        joiner = Joiner(info.sample_rate, job.options.join)
        outcomes: list[ChunkOutcome] = []
        first_chunk_s: float | None = None
        for chunk in job.chunks:
            outcome = self._settle(job, chunk)
            outcomes.append(outcome)
            split_used = outcome.status == "split" or (outcome.status == "gave-up" and len(outcome.chosen) > 1)
            if split_used:
                bounds = [b for _, b, _ in outcome.parts]
                segment = np.concatenate(
                    [
                        joiner.add(t.audio, b, label=t.piece, text=t.text, **_span(t))
                        for t, b in zip(outcome.chosen, bounds, strict=True)
                    ]
                )
            else:
                take = outcome.chosen[0]
                segment = joiner.add(
                    take.audio, chunk.boundary, label=f"c{chunk.index}", text=chunk.text, **_span(take)
                )
            if first_chunk_s is None:
                first_chunk_s = time.perf_counter() - job.started
            if on_chunk is not None:
                on_chunk(chunk.index, segment, info.sample_rate)
        audio = joiner.finish()
        joined_s = time.perf_counter() - job.started
        final: dict[str, Any] | None = None
        check_s = 0.0
        if job.options.final_check:
            started = time.perf_counter()
            final = self.final_check(audio, info.sample_rate, job.text)
            check_s = time.perf_counter() - started
        report = self._report(job, outcomes, joiner, audio, final, first_chunk_s or 0.0, joined_s, check_s)
        return Result(audio, info.sample_rate, report, outcomes)

    def final_check(self, audio: Audio, sample_rate: int, text: str) -> dict[str, Any]:
        """D-sel on a joined output, against the text it was rendered from."""
        return _defect_summary(self.scorer.score([audio], sample_rate, " ".join(paragraphs(text)))[0])

    def render(
        self, text: str, voice: str, options: Options | None = None, on_chunk: ChunkCallback | None = None
    ) -> Result:
        return self.finish(self.start(text, voice, options, streaming=on_chunk is not None), on_chunk)

    # --- the report ---------------------------------------------------------------------------------------------------

    def _identity_summary(self, job: Job, outcomes: list[ChunkOutcome]) -> dict[str, Any]:
        """The identity guard's part of a clip's record: whether it guarded this voice, what it judged, and how many
        chunks went past round 0 (`repair_by_guard`) or were kept least-bad (`least_bad_by_guard`) where a take that
        only the guard rejected would otherwise have been clean."""
        assert self.identity is not None
        refs = self.identity.references
        takes = [t for o in outcomes for t in o.takes] + [t for o in outcomes for _, _, part in o.parts for t in part]

        def by_guard(outcome: ChunkOutcome) -> bool:
            mine = [*outcome.takes, *(t for _, _, part in outcome.parts for t in part)]
            return any(only_identity(t.report) for t in mine)

        return {
            "guarded": self.identity.guards(job.voice),
            "bound": refs.bound,
            "min_speech_s": refs.min_speech_s,
            "ecapa": refs.ecapa,
            "references_sha256": refs.sha256,
            "reference_sha256": refs.files.get(job.voice),
            **counted([t.report for t in takes]),
            "repair_by_guard": sum(
                1
                for o in outcomes
                if o.status != "clean" and any(only_identity(t.report) for t in o.takes if t.round == 0)
            ),
            "least_bad_by_guard": sum(1 for o in outcomes if o.status == "gave-up" and by_guard(o)),
        }

    def _report(
        self,
        job: Job,
        outcomes: list[ChunkOutcome],
        joiner: Joiner,
        audio: Audio,
        final: dict[str, Any] | None,
        first_chunk_s: float,
        joined_s: float,
        check_s: float,
    ) -> dict[str, Any]:
        info = self.backend.info
        duration = audio.size / info.sample_rate
        chunks = []
        for outcome in outcomes:
            chosen = [
                {"piece": t.piece, "round": t.round, "request": t.request, "seed": t.seed, "slot": t.slot}
                for t in outcome.chosen
            ]
            first = outcome.takes[0]
            round0 = [t for t in outcome.takes if t.round == 0]
            entry: dict[str, Any] = {
                "index": outcome.chunk.index,
                "text": outcome.chunk.text,
                "chars": len(outcome.chunk.text),
                "boundary_after": outcome.chunk.boundary,
                "status": outcome.status,
                "warning": outcome.warning,
                "chosen": chosen,
                "chosen_hard": any(t.hard for t in outcome.chosen),
                "first_take_hard": first.hard,
                "round0_hard": sum(t.hard for t in round0),
                "round0_takes": len(round0),
                "candidates": [_summary(t) for t in outcome.takes],
                "timings": {k: round(v, 3) for k, v in outcome.timings.items()},
            }
            if outcome.parts:
                entry["split"] = [
                    {"text": text, "boundary_after": boundary, "candidates": [_summary(t) for t in takes]}
                    for text, boundary, takes in outcome.parts
                ]
            chunks.append(entry)
        render_s = sum(c.future.result().render_s for c in job.calls if c.future.done() and not c.future.exception())
        score_s = sum(o.timings.get("score_s", 0.0) for o in outcomes)
        warnings = [o.warning for o in outcomes if o.warning]
        use_w = job.options.use_w0 and self.w0 is not None
        loop = _loop_totals(job.calls)
        return {
            "renderer": RENDERER_VERSION,
            "text": job.text,
            "voice": job.voice,
            "base": {**info.public(), "clone_mode": job.options.mode or info.mode},
            "options": job.options.public(),
            "selection": {
                "defects": f"D-sel {self.scorer.version}: Whisper large-v3 + wav2vec2 verbatim and forced alignment",
                "rule": "hard-defective rejected; among clean: "
                + (
                    "highest W-0 utility, then fewest soft flags, then seed order"
                    if use_w
                    else "fewest soft flags, then seed order"
                ),
                "w0": W0_ON_NOTE if use_w else W0_OFF_REASON,
            },
            "chunks": chunks,
            "calls": [
                {
                    "request": c.index,
                    "seed": c.seed,
                    "round": c.round,
                    "pieces": [{"piece": k, "copies": n} for k, _t, _o, n in c.pieces],
                    "render_s": round(c.future.result().render_s, 3)
                    if c.future.done() and not c.future.exception()
                    else None,
                    "worker": c.future.result().worker if c.future.done() and not c.future.exception() else None,
                }
                for c in job.calls
            ],
            "output": {
                "duration_s": round(duration, 3),
                "sample_rate": info.sample_rate,
                "joins": joiner.events,
                "final_check": final,
            },
            "timings": {
                "first_chunk_s": round(first_chunk_s, 3),
                "joined_s": round(joined_s, 3),
                "final_check_s": round(check_s, 3),
                "wall_s": round(joined_s + check_s, 3),
                "rtf": round(joined_s / duration, 4) if duration > 0 else None,
                "render_call_s": round(render_s, 3),
                "score_s": round(score_s, 3),
                **({"ride_s": round(sum(r["ride_s"] for r in rides), 4)} if (rides := _rides(outcomes)) else {}),
            },
            "summary": {
                "chunks": len(outcomes),
                "statuses": {s: sum(o.status == s for o in outcomes) for s in STATUSES},
                "candidates": sum(len(o.takes) + sum(len(p[2]) for p in o.parts) for o in outcomes),
                "chosen_hard_chunks": sum(any(t.hard for t in o.chosen) for o in outcomes),
                "first_take_hard_chunks": sum(o.takes[0].hard for o in outcomes),
                "final_defect": None if final is None else final["defect"],
                **({"fast_loop": loop} if loop is not None else {}),  # only where it applies: others read as they did
                **({"identity": self._identity_summary(job, outcomes)} if self.identity is not None else {}),
            },
            "warnings": warnings,
        }
