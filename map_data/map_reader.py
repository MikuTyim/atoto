"""Map title ROI detection, OCR normalization and fuzzy map matching.

The title crop is clamped strictly to the configured normalized ROI before any
signature check, so a bright sky cannot bloat the crop into a full-frame OCR.
OCR itself is always asynchronous (see :mod:`map_data.ocr_worker`).
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Optional

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]

from .map_loader import MapData, MapLoader
from .ocr_worker import OcrWorker

DEFAULT_ROMAN = {
    "I": "1",
    "II": "2",
    "III": "3",
    "IV": "4",
    "V": "5",
    "VI": "6",
    "VII": "7",
    "VIII": "8",
    "IX": "9",
    "X": "10",
    "l": "1",
    "|": "1",
}

_ROMAN_PATTERN = re.compile(r"^(?P<head>.*?)(?P<tail>[IVXl|]{1,4})$")
_SPACES = re.compile(r"[\s\u3000]+")


def half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


@dataclass(frozen=True)
class MapMatch:
    map_id: str
    name: str
    text: str
    score: float
    source: str = "ocr"

    def as_dict(self) -> dict:
        return {
            "map_id": self.map_id,
            "name": self.name,
            "text": self.text,
            "score": round(self.score, 4),
            "source": self.source,
        }


def normalize_map_title(text: str, roman: Optional[dict] = None, suffix: Optional[dict] = None) -> str:
    """Normalize an OCR'd map title (full-width, roman numerals, spacing)."""
    roman = dict(DEFAULT_ROMAN if roman is None else roman)
    suffix = dict(suffix or {})
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", str(text)).strip()
    normalized = normalized.replace("\u00b7", " ").replace("\u2022", " ")
    normalized = _SPACES.sub(" ", normalized)

    tokens = [token for token in normalized.split(" ") if token]
    mapped: list[str] = []
    for token in tokens:
        if token in roman:
            mapped.append(roman[token])
        elif token in suffix:
            mapped.append(suffix[token])
        else:
            mapped.append(token)
    normalized = " ".join(mapped)

    # Attached trailing roman numerals ("月下松林II" -> "月下松林 2").
    attached = _ROMAN_PATTERN.match(normalized)
    if attached and attached.group("tail") in roman and attached.group("head").strip():
        normalized = f"{attached.group('head').strip()} {roman[attached.group('tail')]}"

    # Trailing suffix aliases ("月下松林 二" -> "月下松林 2").
    parts = normalized.split(" ")
    if len(parts) > 1 and parts[-1] in suffix:
        parts[-1] = suffix[parts[-1]]
        normalized = " ".join(parts)
    return _SPACES.sub(" ", normalized).strip()


def title_variants(text: str, roman: Optional[dict] = None, suffix: Optional[dict] = None) -> list[str]:
    """Comparison forms of a title: spaced, unspaced and suffix-free."""
    base = normalize_map_title(text, roman, suffix)
    if not base:
        return []
    variants = {base, base.replace(" ", "")}
    parts = base.split(" ")
    if len(parts) > 1 and parts[-1].isdigit():
        head = " ".join(parts[:-1])
        variants.add(head)
        variants.add(head.replace(" ", ""))
    return sorted(v for v in variants if v)


def _ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
        return 0.80 + 0.19 * (len(shorter) / max(len(longer), 1))
    return difflib.SequenceMatcher(None, a, b).ratio()


def fuzzy_match_title(
    text: str,
    candidates: dict[str, Iterable[str]],
    *,
    roman: Optional[dict] = None,
    suffix: Optional[dict] = None,
    threshold: float = 0.62,
) -> list[tuple[str, float, str]]:
    """Score every candidate map id against an OCR title; best first."""
    forms = title_variants(text, roman, suffix)
    if not forms:
        return []
    base = normalize_map_title(text, roman, suffix)
    scored: list[tuple[str, float, str]] = []
    for map_id, names in candidates.items():
        best = 0.0
        best_name = ""
        for name in names:
            candidate_base = normalize_map_title(str(name), roman, suffix)
            if base and candidate_base and base == candidate_base:
                score = 1.0
            else:
                # Suffix-stripped / unspaced forms may still match, but never
                # outrank an exact title match.
                ratio = 0.0
                for candidate_form in title_variants(str(name), roman, suffix):
                    for form in forms:
                        ratio = max(ratio, _ratio(form, candidate_form))
                score = min(0.92, ratio * 0.92)
            if score > best:
                best, best_name = score, str(name)
        if best >= threshold:
            scored.append((str(map_id), best, best_name))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored


def clamp_roi(shape, roi) -> tuple[int, int, int, int]:
    """Convert a normalized ROI strictly inside ``shape`` (no expansion)."""
    if shape is None or len(shape) < 2:
        return (0, 0, 0, 0)
    height, width = int(shape[0]), int(shape[1])
    nx, ny, nw, nh = _roi_tuple(roi)
    x = half_up(nx * width)
    y = half_up(ny * height)
    w = half_up(nw * width)
    h = half_up(nh * height)
    x = max(0, min(x, width))
    y = max(0, min(y, height))
    w = max(0, min(w, width - x))
    h = max(0, min(h, height - y))
    return (x, y, w, h)


def _roi_tuple(roi) -> tuple[float, float, float, float]:
    if roi is None:
        return (0.0, 0.0, 0.0, 0.0)
    if isinstance(roi, dict):
        return (
            float(roi.get("nx", 0.0) or 0.0),
            float(roi.get("ny", 0.0) or 0.0),
            float(roi.get("nw", 0.0) or 0.0),
            float(roi.get("nh", 0.0) or 0.0),
        )
    values = list(roi)
    while len(values) < 4:
        values.append(0.0)
    return tuple(float(v or 0.0) for v in values[:4])  # type: ignore[return-value]


def has_text_signature(crop, min_bright_ratio: float = 0.02) -> bool:
    """Cheap "does this crop contain text" gate before paying for OCR."""
    if crop is None or getattr(crop, "size", 0) == 0:
        return False
    if cv2 is None:
        return True
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    bright_ratio = float((gray >= 190).mean())
    return bright_ratio >= min_bright_ratio and float(gray.std()) >= 12.0


def canvas_match_score(frame, canvas) -> float:
    """Similarity of a map's minimap canvas inside the frame (0..1)."""
    if cv2 is None or frame is None or canvas is None:
        return 0.0
    try:
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        canvas_img = canvas
        if canvas_img.ndim == 3 and canvas_img.shape[2] == 4:
            canvas_img = cv2.cvtColor(canvas_img, cv2.COLOR_BGRA2BGR)
        canvas_gray = cv2.cvtColor(canvas_img, cv2.COLOR_BGR2GRAY) if canvas_img.ndim == 3 else canvas_img
        if canvas_gray.shape[0] >= frame_gray.shape[0] or canvas_gray.shape[1] >= frame_gray.shape[1]:
            return 0.0
        result = cv2.matchTemplate(frame_gray, canvas_gray, cv2.TM_CCOEFF_NORMED)
        return float(result.max())
    except Exception:
        return 0.0


class MapReader:
    """Async map-title reader with canvas disambiguation."""

    def __init__(
        self,
        loader: MapLoader,
        *,
        aliases_path: str = "",
        title_roi=(0.0, 0.02, 0.42, 0.06),
        min_bright_ratio: float = 0.02,
        ocr: Optional[OcrWorker] = None,
        min_score: float = 0.62,
        canvas_verifier=None,
    ) -> None:
        self.loader = loader
        self.title_roi = _roi_tuple(title_roi)
        self.min_bright_ratio = float(min_bright_ratio)
        self.ocr = ocr
        self.min_score = float(min_score)
        self.canvas_verifier = canvas_verifier
        self.roman: dict[str, str] = dict(DEFAULT_ROMAN)
        self.suffix: dict[str, str] = {}
        self.aliases: dict[str, dict] = {}
        self._current: Optional[MapMatch] = None
        self._candidates: Optional[dict[str, list[str]]] = None
        if aliases_path:
            self.load_aliases(aliases_path)

    # -- configuration -----------------------------------------------------
    def load_aliases(self, path: str) -> bool:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            return False
        if not isinstance(payload, dict):
            return False
        roman = payload.get("roman_tokens")
        if isinstance(roman, dict) and roman:
            self.roman = {str(k): str(v) for k, v in roman.items()}
        suffix = payload.get("suffix_aliases")
        if isinstance(suffix, dict) and suffix:
            self.suffix = {str(k): str(v) for k, v in suffix.items()}
        maps = payload.get("maps")
        if isinstance(maps, dict):
            self.aliases = {str(k): v for k, v in maps.items() if isinstance(v, dict)}
        self._candidates = None
        return True

    @property
    def current(self) -> Optional[MapMatch]:
        return self._current

    def set_current(self, match: Optional[MapMatch]) -> None:
        self._current = match

    def candidate_table(self) -> dict[str, list[str]]:
        if self._candidates is not None:
            return self._candidates
        table: dict[str, list[str]] = {}
        for map_id, meta in self.aliases.items():
            names = [str(meta.get("name", "") or "")] + [str(a) for a in meta.get("aliases", []) or []]
            table[map_id] = [n for n in names if n]
        for map_id in self.loader.available_maps():
            if map_id in table:
                continue
            data = self.loader.load(map_id)
            if data is not None and data.name:
                table[map_id] = [data.name]
            else:
                table.setdefault(map_id, [map_id])
        self._candidates = table
        return table

    # -- detection ---------------------------------------------------------
    def detect(self, frame, *, now: Optional[float] = None, min_interval_result_age: float = 0.0) -> Optional[MapMatch]:
        """Submit a title crop and resolve the newest OCR result (non-blocking)."""
        if frame is None or self.ocr is None:
            return None
        x, y, w, h = clamp_roi(frame.shape, self.title_roi)
        if w <= 4 or h <= 4:
            return None
        crop = frame[y : y + h, x : x + w]
        if has_text_signature(crop, self.min_bright_ratio):
            self.ocr.submit(crop, now=now)
        result = self.ocr.poll()
        if result is None or not result.text:
            return None
        match = self.resolve(result.text, frame=frame)
        if match is not None:
            self._current = match
        return match

    def resolve(self, text: str, *, frame=None) -> Optional[MapMatch]:
        scored = fuzzy_match_title(
            text,
            self.candidate_table(),
            roman=self.roman,
            suffix=self.suffix,
            threshold=self.min_score,
        )
        if not scored:
            return None
        best_id, best_score, best_name = scored[0]
        tied = [item for item in scored if item[1] >= best_score - 0.05]
        if len(tied) > 1:
            resolved = self._disambiguate_with_canvas([item[0] for item in tied], frame)
            if resolved is not None:
                for map_id, score, name in scored:
                    if map_id == resolved:
                        return MapMatch(map_id=map_id, name=name, text=text, score=score, source="canvas")
        return MapMatch(map_id=best_id, name=best_name, text=text, score=best_score, source="ocr")

    def _disambiguate_with_canvas(self, map_ids: list[str], frame) -> Optional[str]:
        if frame is None:
            return None
        if self.canvas_verifier is not None:
            try:
                return self.canvas_verifier(map_ids, frame)
            except Exception:
                return None
        best_id = None
        best_score = 0.0
        for map_id in map_ids:
            data: Optional[MapData] = self.loader.load(map_id)
            if data is None or not data.minimap.has_canvas:
                continue
            score = canvas_match_score(frame, data.minimap.canvas)
            if score > best_score:
                best_id, best_score = map_id, score
        return best_id if best_score >= 0.5 else None

    # -- helpers for world navigation -------------------------------------
    def expected_map(self, map_id: str) -> Optional[MapMatch]:
        """Resolve a known map id straight from metadata (no OCR round trip)."""
        data = self.loader.load(map_id)
        if data is None:
            return None
        return MapMatch(map_id=str(map_id), name=data.name, text=data.name, score=1.0, source="metadata")

    def stats_dict(self) -> dict:
        return {
            "current_map": self._current.map_id if self._current else "",
            "current_name": self._current.name if self._current else "",
            "title_roi": list(self.title_roi),
            "ocr": self.ocr.stats_dict() if self.ocr is not None else {"ready": False},
            "aliases": len(self.aliases),
            "map_dir": self.loader.directory,
            "map_files": len(self.loader.available_maps()),
        }


def map_dir_exists(path: str) -> bool:
    return bool(path) and os.path.isdir(path)
