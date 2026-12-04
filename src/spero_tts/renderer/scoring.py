"""How candidates are judged: D-sel on every candidate, and the W-0 switch (off by default).

**D-sel** (`docs/ruler-v3.md` §3) is the defect layer as frozen for selection: Whisper large-v3 words
(`spero.judges.asr.Transcriber`), the wav2vec2 verbatim pass and forced alignment of the text
(`spero.judges.asr.ReferenceAligner`), and `spero.judges.defects.analyse` with the `provisional-2` thresholds
(`spero_tts/data/defect-thresholds.json`). Each candidate is analysed at its native rate, as the base produced it, so
clipping plateaus and digital-zero dropouts survive. Whisper runs `workers` model replicas at once; candidates of one
chunk are scored concurrently. In memory and uncached, a candidate is resampled once for both recognisers and never
digested, which is why `_one` calls their backends and not `Transcriber.transcribe` and `ReferenceAligner.align`, the
ruler's pinned file (`docs/ruler-preregistration.md` §11.2): the reports are the same (`tests/test_renderer.py`).

**W-0** (`docs/ruler-v3.md` §4.2, `spero.ruler.selector`) is the zero-parameter within-voice utility: UTMOSv2, SCOREQ,
Audiobox PQ and CE and DeEAR, z-scored across one chunk's candidates. It is off by default because W is not unlocked
for best-of-N: G0 v3 has not passed (W1-W6, including the W4 Goodhart check), and on clean pairs its members are near
chance (0.50-0.59 against a 0.76 human ceiling). Until then the fallback rule decides among clean candidates: fewest
soft flags, then seed order (§4.6). Turning it on (`--w0`) is for experiments; DeEAR's fused score needs
`SPERO_DEEAR_FUSION=1` (decision #45), and without it every utility is NaN and the fallback decides anyway.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from spero_tts.audio.io import resample
from spero_tts.judges.asr import (
    ASR_SAMPLE_RATE,
    ReferenceAligner,
    Transcriber,
    align_best_reading,
    ctc_greedy_words,
)
from spero_tts.judges.defects import DEFAULT_THRESHOLDS, DefectReport, DefectThresholds, analyse, load_thresholds

Audio = npt.NDArray[np.float32]

DSEL_VERSION = "provisional-2"
W0_OFF_REASON = (
    "W-0 is off: W is not unlocked for best-of-N until G0 v3 passes (docs/ruler-v3.md §4.6, W1-W6 including the W4 "
    "Goodhart check), and its members are near chance on clean pairs; among clean candidates the fallback decides: "
    "fewest soft flags, then seed order."
)
W0_ON_NOTE = (
    "W-0 is on (experimental): among clean candidates the highest W-0 utility wins, z-scored within the chunk's "
    "candidates; NaN utilities (a judge failed, or DeEAR without SPERO_DEEAR_FUSION=1) fall back to fewest soft "
    "flags, then seed order. W is not unlocked by G0 v3, so this is not the default."
)


class DefectScorer(Protocol):
    @property
    def version(self) -> str: ...

    def load(self) -> None: ...

    def score(self, audios: Sequence[Audio], sample_rate: int, text: str) -> list[DefectReport]: ...


class DSel:
    """D-sel over in-memory clips (module docstring)."""

    def __init__(
        self,
        thresholds: Path = DEFAULT_THRESHOLDS,
        *,
        workers: int = 4,
        device: str | None = None,
        require_version: str | None = DSEL_VERSION,
    ) -> None:
        self.thresholds: DefectThresholds = load_thresholds(thresholds)
        if require_version is not None and self.thresholds.version != require_version:
            raise ValueError(f"{thresholds}: version {self.thresholds.version}, the renderer uses {require_version}")
        self.whisper = Transcriber(engine="whisper", workers=workers, device=device)
        self.aligner = ReferenceAligner(workers=workers, device=device)
        self._pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="dsel")
        self._cpu_pool = ThreadPoolExecutor(max_workers=max(6, workers), thread_name_prefix="dsel-cpu")
        self.load_s = 0.0

    @property
    def version(self) -> str:
        return self.thresholds.version

    def load(self) -> None:
        import time

        started = time.perf_counter()
        loaders = [threading.Thread(target=self.whisper.load), threading.Thread(target=self.aligner.load)]
        for thread in loaders:
            thread.start()
        for thread in loaders:
            thread.join()
        self.load_s = time.perf_counter() - started

    def _one(self, audio: Audio, sample_rate: int, text: str) -> DefectReport:
        audio_16k = resample(audio, sample_rate, ASR_SAMPLE_RATE)
        words, transcript, _ = self.whisper._get_backend()(audio_16k)
        post = self.aligner._get_backend().posteriors(audio_16k)
        verbatim, greedy = ctc_greedy_words(post.probs, post.labels, blank=post.blank, delimiter=post.delimiter)
        alignment = align_best_reading(post, text, greedy)
        report = analyse(
            audio,
            sample_rate,
            text,
            words,
            transcript=transcript,
            verbatim=verbatim,
            alignment=alignment,
            thresholds=self.thresholds,
        )
        report._alignment = alignment
        return report

    def score(self, audios: Sequence[Audio], sample_rate: int, text: str) -> list[DefectReport]:
        if not audios:
            return []
        if len(audios) == 1:
            return [self._one(audios[0], sample_rate, text)]

        whisper_backend = self.whisper._get_backend()
        aligner_backend = self.aligner._get_backend()
        batch_whisper = getattr(whisper_backend, "transcribe_batch", None)
        if not callable(batch_whisper):
            return list(self._pool.map(lambda a: self._one(a, sample_rate, text), audios))

        # Resample once for both recognisers, then overlap batched Whisper with wav2vec2 + parallel Viterbi alignment.
        audios_16k = list(self._cpu_pool.map(lambda a: resample(a, sample_rate, ASR_SAMPLE_RATE), audios))
        whisper_future = self._cpu_pool.submit(batch_whisper, audios_16k)

        # Pipeline wav2vec2 (~9 ms/clip on Blackwell) into parallel CPU Viterbi, hidden behind Whisper.
        def _align_one(post: Any) -> tuple[list[Any], Any]:
            verbatim, greedy = ctc_greedy_words(post.probs, post.labels, blank=post.blank, delimiter=post.delimiter)
            alignment = align_best_reading(post, text, greedy)
            return verbatim, alignment

        align_futures = [self._cpu_pool.submit(_align_one, aligner_backend.posteriors(a16)) for a16 in audios_16k]
        whisper_results = whisper_future.result()
        aligned_results = [fut.result() for fut in align_futures]

        def _analyse_one(item: tuple[Audio, tuple[Any, str, str], tuple[Any, Any]]) -> DefectReport:
            audio, (words, transcript, _), (verbatim, alignment) = item
            report = analyse(
                audio,
                sample_rate,
                text,
                words,
                transcript=transcript,
                verbatim=verbatim,
                alignment=alignment,
                thresholds=self.thresholds,
            )
            report._alignment = alignment
            return report

        return list(
            self._cpu_pool.map(
                _analyse_one,
                list(zip(audios, whisper_results, aligned_results, strict=True)),
            )
        )

class W0:
    pass
