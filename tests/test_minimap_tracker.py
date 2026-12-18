"""Minimap localization math and 60 Hz tracker behaviour (synthetic canvases)."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from map_data.map_loader import MapData, MiniMapMeta, Rope
from map_data.minimap_tracker import (
    Kalman1D,
    MinimapConfig,
    MinimapTracker,
    half_up_scale,
    magnification_scale,
    native_to_world,
    scaled_dims,
)


def make_canvas(width: int = 120, height: int = 60) -> np.ndarray:
    canvas = np.zeros((height, width, 3), np.uint8)
    for y in range(height):
        canvas[y, :, 1] = (y * 3) % 120
    for x in range(0, width, 12):
        cv2.rectangle(canvas, (x, 4), (x + 5, height - 5), (60, 40, 30), 1)
    # Static yellow sandstone tile: must be rejected as a false player dot.
    cv2.rectangle(canvas, (18, 20), (30, 32), (0, 220, 235), -1)
    return canvas


def make_frame(canvas: np.ndarray, *, offset=(10, 10), dot=None, size=(180, 120)) -> np.ndarray:
    frame = np.zeros((size[1], size[0], 3), np.uint8)
    ox, oy = offset
    ch, cw = canvas.shape[:2]
    frame[oy : oy + ch, ox : ox + cw] = canvas
    if dot is not None:
        cv2.circle(frame, (ox + dot[0], oy + dot[1]), 3, (0, 235, 235), -1)
    return frame


def make_map(canvas: np.ndarray, *, center_x=0.0, center_y=0.0, ropes=(), mag=2.0) -> MapData:
    return MapData(
        map_id="test",
        name="test",
        minimap=MiniMapMeta(
            width=canvas.shape[1],
            height=canvas.shape[0],
            center_x=center_x,
            center_y=center_y,
            magnification=mag,
            canvas=canvas,
        ),
        ropes=tuple(ropes),
    )


class MinimapMathTest(unittest.TestCase):
    def test_half_up_scaling(self) -> None:
        self.assertEqual(half_up_scale(2.5), 3)
        self.assertEqual(half_up_scale(3.5), 4)
        self.assertEqual(half_up_scale(200 * 1.5), 300)
        self.assertEqual(half_up_scale(201 * 1.5), 302)

    def test_scaled_dims_prefers_half_up(self) -> None:
        self.assertEqual(scaled_dims(201, 91, 1.5), (302, 137))

    def test_magnification_scale(self) -> None:
        self.assertEqual(magnification_scale(0), 1.0)
        self.assertEqual(magnification_scale(2), 4.0)
        self.assertEqual(magnification_scale(1.5), 2.0 ** 1.5)

    def test_native_to_world_uses_half_cell_centering_and_feet_offset(self) -> None:
        wx, wy = native_to_world(10, 4, magnification=2, center_x=100.0, center_y=50.0, feet_offset=56.0)
        self.assertAlmostEqual(wx, (10 + 0.5) * 4 - 100.0)
        self.assertAlmostEqual(wy, 4 * 4 - 50.0 + 56.0)

    def test_kalman_impulse_and_measurement(self) -> None:
        kalman = Kalman1D(0.0, process_var=1.0, measure_var=10.0)
        kalman.update(100.0)
        self.assertAlmostEqual(kalman.x, 100.0)
        kalman.predict(0.1, 50.0)
        self.assertGreater(kalman.x, 100.0)
        kalman.add_impulse(3.0)
        self.assertGreater(kalman.x, 103.0)


class MinimapTrackerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.canvas = make_canvas()
        self.config = MinimapConfig(roi=(0.0, 0.0, 1.0, 1.0), template_threshold=0.72, scroll_jump_px=6, scroll_consensus_frames=3)

    def test_first_sample_localizes_player(self) -> None:
        tracker = MinimapTracker(self.config)
        tracker.set_map(make_map(self.canvas))
        frame = make_frame(self.canvas, dot=(80, 40))
        sample = tracker.update(frame, now=1.0)
        self.assertIsNotNone(sample)
        assert sample is not None
        self.assertAlmostEqual(sample.raw_wx, (80 + 0.5) * 4, places=1)
        self.assertAlmostEqual(sample.wx, sample.raw_wx, places=3)
        self.assertGreater(sample.match_score, 0.8)
        self.assertGreater(sample.confidence, 0.5)

    def test_static_yellow_tile_is_not_a_player_dot(self) -> None:
        tracker = MinimapTracker(self.config)
        tracker.set_map(make_map(self.canvas))
        sample = tracker.update(make_frame(self.canvas, dot=None), now=1.0)
        self.assertIsNone(sample)
        self.assertGreaterEqual(tracker.stats.lost, 1)

    def test_scroll_jump_requires_consensus(self) -> None:
        tracker = MinimapTracker(self.config)
        tracker.set_map(make_map(self.canvas))
        self.assertIsNotNone(tracker.update(make_frame(self.canvas, offset=(10, 10), dot=(80, 40)), now=1.0))
        shifted = make_frame(self.canvas, offset=(30, 10), dot=(80, 40))
        self.assertIsNone(tracker.update(shifted, now=1.1))
        self.assertIsNone(tracker.update(shifted, now=1.2))
        self.assertIsNotNone(tracker.update(shifted, now=1.3))
        self.assertEqual(tracker.stats.rejected_jumps, 2)

    def test_rope_anchoring_snaps_x(self) -> None:
        rope = Rope(id=0, x=100.0, y1=0.0, y2=600.0, kind="ladder")
        tracker = MinimapTracker(self.config)
        tracker.set_map(make_map(self.canvas, center_x=242.0 - rope.x, ropes=(rope,)))
        frame = make_frame(self.canvas, dot=(60, 30))
        sample = tracker.update(frame, now=1.0, dir_cmd=0, exec_state="EXEC_CLIMB")
        self.assertIsNotNone(sample)
        assert sample is not None
        self.assertTrue(sample.anchored)
        self.assertAlmostEqual(sample.wx, rope.x, places=1)

    def test_tap_impulse_moves_estimate(self) -> None:
        tracker = MinimapTracker(self.config)
        tracker.set_map(make_map(self.canvas))
        frame = make_frame(self.canvas, dot=(60, 30))
        first = tracker.update(frame, now=1.0)
        second = tracker.update(frame, now=1.2, tap_px=12.0, tap_dt=0.1)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        assert first is not None and second is not None
        self.assertGreater(second.wx, first.wx)


if __name__ == "__main__":
    unittest.main()
