"""Map data access: WZ export / JSON metadata, OCR and 60 Hz localization.

All inputs are read-only frame arrays; nothing here talks to the game process.
"""

from .map_loader import (  # noqa: F401
    MapData,
    MapLoader,
    MiniMapMeta,
    MobSpawn,
    Platform,
    Portal,
    Rope,
)
from .minimap_tracker import (  # noqa: F401
    Kalman1D,
    MinimapConfig,
    MinimapSample,
    MinimapTracker,
    half_up_scale,
    magnification_scale,
    native_to_world,
    scaled_dims,
)
from .map_reader import MapMatch, MapReader, clamp_roi, fuzzy_match_title, normalize_map_title  # noqa: F401

__all__ = [
    "MapData",
    "MapLoader",
    "MiniMapMeta",
    "MobSpawn",
    "Platform",
    "Portal",
    "Rope",
    "Kalman1D",
    "MinimapConfig",
    "MinimapSample",
    "MinimapTracker",
    "half_up_scale",
    "magnification_scale",
    "native_to_world",
    "scaled_dims",
    "MapMatch",
    "MapReader",
    "clamp_roi",
    "fuzzy_match_title",
    "normalize_map_title",
]
