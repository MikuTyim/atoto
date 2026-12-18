"""YOLO inference wrapper with graceful backend fallback.

Backends, in order of preference: CUDA FP16 (torch/ultralytics) -> ONNX Runtime
(DirectML/CUDA/CPU) -> unavailable stub. The stub keeps the whole pipeline
runnable on a machine without weights: combat simply sees "no mobs".

Inference happens only on keyframes and always in the caller's worker thread
(see :mod:`vision.hybrid_pipeline`), never on the 60 Hz capture loop.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_dict(self) -> dict:
        return {
            "cls": self.cls_name,
            "conf": round(self.conf, 3),
            "box": [round(self.x1, 1), round(self.y1, 1), round(self.x2, 1), round(self.y2, 1)],
        }


def _iou(a: Detection, b: Detection) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a.area + b.area - inter
    return 0.0 if union <= 0 else inter / union


class YoloDetector:
    """Lazy-loading detector with live-tunable confidence/stride settings."""

    def __init__(
        self,
        model_path: str = "",
        *,
        backend: str = "auto",
        input_width: int = 640,
        input_height: int = 640,
        conf: float = 0.4,
        iou: float = 0.45,
        classes: Optional[Sequence[str]] = None,
        exclude_rects: Iterable[tuple[float, float, float, float]] = (),
        device: str = "auto",
    ) -> None:
        self.model_path = model_path or ""
        self.requested_backend = backend
        self.input_width = int(input_width)
        self.input_height = int(input_height)
        self.conf = float(conf)
        self.iou = float(iou)
        self.classes = list(classes or ["mob", "mob_dying", "drop", "player_left", "player_center", "player_right"])
        self.exclude_rects = tuple(exclude_rects)
        self.device = device
        self.backend = "unavailable"
        self._model = None
        self._session = None
        self._loaded = False
        self._load_error = ""
        self._last_infer_ms = 0.0

    # -- lifecycle ---------------------------------------------------------
    @property
    def available(self) -> bool:
        return self.backend != "unavailable"

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def last_infer_ms(self) -> float:
        return self._last_infer_ms

    def set_exclude_rects(self, rects: Iterable[tuple[float, float, float, float]]) -> None:
        self.exclude_rects = tuple(rects)

    def load(self) -> str:
        if self._loaded:
            return self.backend
        self._loaded = True
        if not self.model_path or not os.path.isfile(self.model_path):
            self._load_error = "model_missing"
            self.backend = "unavailable"
            return self.backend
        prefer_onnx = self.model_path.lower().endswith(".onnx")
        if not prefer_onnx and self.requested_backend in ("auto", "torch", "cuda"):
            if self._load_torch():
                return self.backend
        if self.requested_backend in ("auto", "onnx", "directml", "cpu") or prefer_onnx:
            if self._load_onnx():
                return self.backend
        self.backend = "unavailable"
        return self.backend

    def _load_torch(self) -> bool:
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:
            self._load_error = f"torch_unavailable:{exc}"
            return False
        try:
            self._model = YOLO(self.model_path)
            self.backend = "torch"
            try:
                import torch  # type: ignore

                if self.device in ("auto", "cuda") and torch.cuda.is_available():
                    self._model.to("cuda")
                    self.backend = "torch-cuda"
                    self._half = True
            except Exception:
                self.backend = "torch-cpu"
            return True
        except Exception as exc:
            self._load_error = f"torch_load_failed:{exc}"
            self._model = None
            return False

    def _load_onnx(self) -> bool:
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as exc:
            self._load_error = f"onnx_unavailable:{exc}"
            return False
        providers = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        try:
            available = set(ort.get_available_providers())
            chosen = [p for p in providers if p in available]
            self._session = ort.InferenceSession(self.model_path, providers=chosen or ["CPUExecutionProvider"])
            self.backend = "onnx:" + (chosen[0] if chosen else "CPUExecutionProvider")
            return True
        except Exception as exc:
            self._load_error = f"onnx_load_failed:{exc}"
            self._session = None
            return False

    def warmup(self, rounds: int = 2) -> None:
        if not self.available:
            return
        dummy = np.zeros((self.input_height, self.input_width, 3), dtype=np.uint8)
        for _ in range(max(0, int(rounds))):
            self.detect(dummy, apply_exclusions=False)

    # -- inference ---------------------------------------------------------
    def detect(self, frame, *, apply_exclusions: bool = True) -> list[Detection]:
        if frame is None:
            return []
        if not self._loaded:
            self.load()
        if self.backend == "unavailable":
            return []
        started = time.perf_counter()
        try:
            if self._session is not None:
                detections = self._detect_onnx(frame)
            else:
                detections = self._detect_torch(frame)
        except Exception as exc:  # inference failure must not kill the loop
            self._load_error = f"infer_failed:{exc}"
            return []
        self._last_infer_ms = (time.perf_counter() - started) * 1000.0
        detections = [d for d in detections if d.conf >= self.conf]
        if apply_exclusions:
            detections = self._drop_excluded(detections, frame.shape)
        return detections

    def _detect_torch(self, frame) -> list[Detection]:
        results = self._model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=max(self.input_width, self.input_height),
            verbose=False,
        )
        out: list[Detection] = []
        for result in results or []:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            names = getattr(result, "names", {}) or {}
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf[0]) if box.conf is not None else 0.0
                cls_id = int(box.cls[0]) if box.cls is not None else 0
                out.append(
                    Detection(
                        cls_id=cls_id,
                        cls_name=str(names.get(cls_id, self._class_name(cls_id))),
                        conf=conf,
                        x1=float(xyxy[0]),
                        y1=float(xyxy[1]),
                        x2=float(xyxy[2]),
                        y2=float(xyxy[3]),
                    )
                )
        return out

    def _detect_onnx(self, frame) -> list[Detection]:
        if cv2 is None:
            return []
        blob, scale, pad = self._letterbox(frame)
        session = self._session
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: blob})
        if not outputs:
            return []
        predictions = np.squeeze(outputs[0])
        if predictions.ndim == 1:
            predictions = predictions.reshape(1, -1)
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T
        out: list[Detection] = []
        for row in predictions:
            if row.shape[0] < 6:
                continue
            scores = row[4:]
            cls_id = int(np.argmax(scores))
            conf = float(scores[cls_id])
            if conf < self.conf:
                continue
            cx, cy, w, h = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            x1 = (cx - w / 2 - pad[0]) / scale
            y1 = (cy - h / 2 - pad[1]) / scale
            x2 = (cx + w / 2 - pad[0]) / scale
            y2 = (cy + h / 2 - pad[1]) / scale
            out.append(
                Detection(
                    cls_id=cls_id,
                    cls_name=self._class_name(cls_id),
                    conf=conf,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return _nms(out, self.iou)

    def _letterbox(self, frame):
        height, width = frame.shape[:2]
        scale = min(self.input_width / max(width, 1), self.input_height / max(height, 1))
        new_w, new_h = int(round(width * scale)), int(round(height * scale))
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_height, self.input_width, 3), 114, dtype=np.uint8)
        pad_x = (self.input_width - new_w) // 2
        pad_y = (self.input_height - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return blob, scale, (pad_x, pad_y)

    def _class_name(self, cls_id: int) -> str:
        if 0 <= cls_id < len(self.classes):
            return self.classes[cls_id]
        return f"cls{cls_id}"

    # -- filtering ---------------------------------------------------------
    def _drop_excluded(self, detections: list[Detection], shape) -> list[Detection]:
        if not self.exclude_rects:
            return detections
        height, width = shape[0], shape[1]
        rects = []
        for nx, ny, nw, nh in self.exclude_rects:
            rects.append((nx * width, ny * height, (nx + nw) * width, (ny + nh) * height))
        kept: list[Detection] = []
        for det in detections:
            covered = 0.0
            for x1, y1, x2, y2 in rects:
                ix1, iy1 = max(det.x1, x1), max(det.y1, y1)
                ix2, iy2 = min(det.x2, x2), min(det.y2, y2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if det.area > 0:
                    covered = max(covered, inter / det.area)
            if covered < 0.5:
                kept.append(det)
        return kept

    def stats_dict(self) -> dict:
        return {
            "backend": self.backend,
            "available": self.available,
            "model": os.path.basename(self.model_path) if self.model_path else "",
            "conf": self.conf,
            "iou": self.iou,
            "input": [self.input_width, self.input_height],
            "last_infer_ms": round(self._last_infer_ms, 2),
            "error": self._load_error,
        }


def _nms(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    ordered = sorted(detections, key=lambda d: d.conf, reverse=True)
    kept: list[Detection] = []
    for det in ordered:
        if all(_iou(det, other) <= iou_threshold for other in kept if other.cls_id == det.cls_id):
            kept.append(det)
    return kept
