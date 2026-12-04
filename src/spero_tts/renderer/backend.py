"""In-process GPU worker queue implementing the Engine backend protocol without subprocesses or temp files."""

from __future__ import annotations

import heapq
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

Audio = npt.NDArray[np.float32]

AHEAD_PRIORITY = 10
REPAIR_PRIORITY = 0


@dataclass(frozen=True, slots=True)
class BaseInfo:
    """Metadata describing the loaded Spero-1 base and adapter stack."""

    name: str
    sample_rate: int
    max_batch: int = 16
    max_batch_chars: int = 3200
    mode: str = "locked"
    version: str = "spero-1.0"
    base_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

    def public(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "sample_rate": self.sample_rate,
            "max_batch": self.max_batch,
            "max_batch_chars": self.max_batch_chars,
            "mode": self.mode,
            "version": self.version,
            "base_model": self.base_model,
        }


@dataclass(slots=True)
class RenderBatch:
    """One render call's output: one float32 clip per text at the native 24 kHz sample rate."""

    audios: list[Audio]
    sample_rate: int
    seed: int
    render_s: float
    queued_s: float
    worker: int = 0
    loop: dict[str, int] | None = None


@dataclass(order=True)
class _QueuedWork:
    priority: int
    seq: int
    voice: str = field(compare=False)
    texts: list[str] = field(compare=False)
    seed: int = field(compare=False)
    submitted_at: float = field(compare=False)
    future: Future[RenderBatch] = field(compare=False)


class Backend:
    """Minimal backend protocol consumed by `spero_tts.renderer.engine.Engine`."""

    info: BaseInfo

    def submit(
        self,
        voice: str,
        texts: Sequence[str],
        seed: int,
        *,
        priority: int = AHEAD_PRIORITY,
        mode: str | None = None,
    ) -> Future[RenderBatch]:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class InProcessBackend(Backend):
    """Single-process priority-queued GPU executor over `SperoModel`."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.info = BaseInfo(
            name="spero-1",
            sample_rate=model.sample_rate,
            max_batch=16,
            max_batch_chars=3200,
            mode="locked",
            version=model.version,
            base_model=model.base_model,
        )
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._heap: list[_QueuedWork] = []
        self._seq = 0
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="spero-gpu", daemon=True)
        self._thread.start()

    def submit(
        self,
        voice: str,
        texts: Sequence[str],
        seed: int,
        *,
        priority: int = AHEAD_PRIORITY,
        mode: str | None = None,
    ) -> Future[RenderBatch]:
        del mode
        fut: Future[RenderBatch] = Future()
        with self._cond:
            if self._closed:
                fut.set_exception(RuntimeError("SperoTTS backend is closed"))
                return fut
            self._seq += 1
            heapq.heappush(
                self._heap,
                _QueuedWork(
                    priority=priority,
                    seq=self._seq,
                    voice=str(voice),
                    texts=list(texts),
                    seed=int(seed),
                    submitted_at=time.perf_counter(),
                    future=fut,
                ),
            )
            self._cond.notify()
        return fut

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._heap and not self._closed:
                    self._cond.wait()
                if self._closed and not self._heap:
                    return
                work = heapq.heappop(self._heap)
            if not work.future.set_running_or_notify_cancel():
                continue
            started = time.perf_counter()
            queued_s = started - work.submitted_at
            try:
                audios, sr, loop_counts = self.model.render_many(work.texts, work.voice, seed=work.seed)
                batch = RenderBatch(
                    audios=[np.asarray(a, dtype=np.float32) for a in audios],
                    sample_rate=int(sr),
                    seed=work.seed,
                    render_s=time.perf_counter() - started,
                    queued_s=queued_s,
                    worker=0,
                    loop=loop_counts,
                )
            except BaseException as exc:
                work.future.set_exception(exc)
            else:
                work.future.set_result(batch)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            while self._heap:
                item = heapq.heappop(self._heap)
                item.future.cancel()
            self._cond.notify_all()
        self._thread.join(timeout=10.0)
