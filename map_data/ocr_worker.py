"""Isolated OCR worker.

Map-title and status-bar OCR must never stall the 60 Hz capture loop, so the
engine runs in its own process and the main loop only touches bounded queues:

  * ``submit(image)`` never blocks — a busy worker drops the request;
  * ``poll()`` returns the newest finished result, or ``None``.

The engine import is lazy so a missing RapidOCR install degrades to an
"unavailable" worker instead of breaking startup.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class OcrResult:
    text: str
    confidence: float
    backend: str
    latency_ms: float
    timestamp: float

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "backend": self.backend,
            "latency_ms": round(self.latency_ms, 2),
        }


@dataclass
class OcrStats:
    submitted: int = 0
    dropped: int = 0
    results: int = 0
    errors: int = 0

    def as_dict(self) -> dict:
        return {
            "submitted": self.submitted,
            "dropped": self.dropped,
            "results": self.results,
            "errors": self.errors,
        }


def _load_engine(backend: str):
    """Return ``(callable(image) -> (text, conf), name)`` or ``(None, reason)``."""
    candidates: list[str] = []
    if backend in ("auto", "rapidocr", "rapidocr_onnxruntime"):
        candidates.extend(["rapidocr_onnxruntime", "rapidocr"])
    for module_name in candidates:
        try:
            module = __import__(module_name, fromlist=["RapidOCR"])
            engine_cls = getattr(module, "RapidOCR", None)
            if engine_cls is None:
                continue
            engine = engine_cls()
        except Exception:
            continue

        def run(image, _engine=engine):
            result = _engine(image)
            payload = result[0] if isinstance(result, tuple) else result
            if not payload:
                return "", 0.0
            parts: list[str] = []
            scores: list[float] = []
            for item in payload:
                if isinstance(item, (list, tuple)) and len(item) >= 3:
                    parts.append(str(item[1]))
                    try:
                        scores.append(float(item[2]))
                    except (TypeError, ValueError):
                        pass
            text = "".join(parts)
            conf = sum(scores) / len(scores) if scores else 0.0
            return text, conf

        return run, module_name
    return None, "unavailable"


def _worker_main(in_q, out_q, backend: str) -> None:
    engine, name = _load_engine(backend)
    try:
        out_q.put({"type": "ready", "backend": name, "available": engine is not None}, block=False)
    except queue.Full:  # pragma: no cover
        pass
    while True:
        try:
            item = in_q.get(timeout=0.5)
        except queue.Empty:
            continue
        if item is None:
            return
        began = time.perf_counter()
        try:
            if engine is None:
                text, conf = "", 0.0
            else:
                text, conf = engine(item)
        except Exception as exc:  # keep the worker alive on engine errors
            try:
                out_q.put({"type": "error", "detail": str(exc)}, block=False)
            except queue.Full:
                pass
            continue
        payload = {
            "type": "result",
            "text": text,
            "confidence": conf,
            "backend": name,
            "latency_ms": (time.perf_counter() - began) * 1000.0,
            "timestamp": time.time(),
        }
        try:
            out_q.put(payload, block=False)
        except queue.Full:
            try:
                out_q.get_nowait()
                out_q.put(payload, block=False)
            except (queue.Empty, queue.Full):
                pass


class OcrWorker:
    """Non-blocking façade over the OCR subprocess."""

    def __init__(self, backend: str = "auto", *, max_hz: float = 2.0, start_timeout_sec: float = 5.0) -> None:
        self.backend = backend
        self.min_interval = 1.0 / max(0.1, float(max_hz))
        self.start_timeout_sec = float(start_timeout_sec)
        self.stats = OcrStats()
        self._ctx = mp.get_context("spawn")
        self._in: Any = None
        self._out: Any = None
        self._proc: Any = None
        self._ready = False
        self._available = False
        self._backend_name = backend
        self._last_submit_at = 0.0
        self._last_result: Optional[OcrResult] = None
        self._last_error = ""

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> bool:
        if self._proc is not None:
            return self._ready
        try:
            self._in = self._ctx.Queue(maxsize=1)
            self._out = self._ctx.Queue(maxsize=2)
            self._proc = self._ctx.Process(
                target=_worker_main,
                args=(self._in, self._out, self.backend),
                name="atoto-ocr",
                daemon=True,
            )
            self._proc.start()
        except Exception as exc:  # pragma: no cover - platform dependent
            self._last_error = str(exc)
            self._proc = None
            return False
        deadline = time.monotonic() + self.start_timeout_sec
        while time.monotonic() < deadline:
            message = self._drain_one(timeout=0.1)
            if message is not None and message.get("type") == "ready":
                self._ready = True
                self._available = bool(message.get("available", False))
                self._backend_name = str(message.get("backend", self.backend))
                return True
        return False

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        self._ready = False
        if proc is None:
            return
        try:
            if self._in is not None:
                self._in.put(None, timeout=0.2)
        except Exception:
            pass
        try:
            proc.join(timeout=1.0)
        except Exception:
            pass
        if proc.is_alive():  # pragma: no cover - defensive
            try:
                proc.terminate()
            except Exception:
                pass

    # -- usage -------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def available(self) -> bool:
        return self._available

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def last_result(self) -> Optional[OcrResult]:
        return self._last_result

    def submit(self, image, *, now: Optional[float] = None) -> bool:
        """Queue a crop for OCR. Never blocks; returns False when dropped."""
        if not self._ready or self._in is None or image is None:
            self.stats.dropped += 1
            return False
        now = time.monotonic() if now is None else now
        if now - self._last_submit_at < self.min_interval:
            self.stats.dropped += 1
            return False
        self._last_submit_at = now
        self.stats.submitted += 1
        try:
            self._in.put_nowait(image)
            return True
        except queue.Full:
            self.stats.dropped += 1
            return False

    def poll(self) -> Optional[OcrResult]:
        """Drain finished results; return the newest one (never blocks)."""
        newest: Optional[OcrResult] = None
        while True:
            message = self._drain_one(timeout=0.0)
            if message is None:
                break
            if message.get("type") == "result":
                newest = OcrResult(
                    text=str(message.get("text", "")),
                    confidence=float(message.get("confidence", 0.0) or 0.0),
                    backend=str(message.get("backend", self._backend_name)),
                    latency_ms=float(message.get("latency_ms", 0.0) or 0.0),
                    timestamp=float(message.get("timestamp", time.time())),
                )
                self.stats.results += 1
            elif message.get("type") == "error":
                self.stats.errors += 1
                self._last_error = str(message.get("detail", ""))
        if newest is not None:
            self._last_result = newest
        return newest

    def _drain_one(self, *, timeout: float) -> Optional[dict]:
        if self._out is None:
            return None
        try:
            message = self._out.get(timeout=timeout) if timeout > 0 else self._out.get_nowait()
        except (queue.Empty, EOFError, OSError):
            return None
        return message if isinstance(message, dict) else None

    def stats_dict(self) -> dict:
        payload = self.stats.as_dict()
        payload.update(
            {
                "ready": self._ready,
                "available": self._available,
                "backend": self._backend_name,
                "last_text": self._last_result.text if self._last_result else "",
                "last_error": self._last_error,
            }
        )
        return payload
