"""Map loading, OCR normalization, ROI clamping and worker isolation tests."""

from __future__ import annotations

import os
import unittest

import numpy as np

from map_data.map_loader import MapData, MapLoader
from map_data.map_reader import (
    MapReader,
    clamp_roi,
    fuzzy_match_title,
    has_text_signature,
    normalize_map_title,
    title_variants,
)
from map_data.minimap_tracker import MinimapConfig
from map_data.ocr_worker import OcrWorker


class MapLoaderTest(unittest.TestCase):
    def test_slope_segments_are_preserved(self) -> None:
        data = MapLoader.from_dict(
            {
                "map_id": "9",
                "platforms": [
                    {"id": 2, "x1": 0, "y1": 500, "x2": 100, "y2": 400, "segments": [[0, 500, 50, 450], [50, 450, 100, 400]]}
                ],
            }
        )
        self.assertEqual(len(data.platforms[0].segments), 2)
        self.assertAlmostEqual(data.platforms[0].y_at(25), 475.0, places=3)
        self.assertAlmostEqual(data.platforms[0].y_at(75), 425.0, places=3)

    def test_ropes_sorted_by_upper_bound(self) -> None:
        data = MapLoader.from_dict(
            {
                "map_id": "9",
                "ladderRopes": [
                    {"x": 10, "y1": 600, "y2": 800},
                    {"x": 20, "y1": 200, "y2": 400},
                ],
            }
        )
        self.assertEqual([rope.top for rope in data.ropes], [200, 600])
        self.assertEqual([rope.id for rope in data.ropes], [0, 1])

    def test_malformed_entries_are_skipped(self) -> None:
        data = MapLoader.from_dict({"map_id": "9", "platforms": [{"x1": "bad"}, {"x1": 0, "x2": 10, "y1": 0, "y2": 0}]})
        self.assertEqual(len(data.platforms), 1)

    def test_minimap_metadata(self) -> None:
        data = MapLoader.from_dict(
            {"map_id": "9", "miniMap": {"width": 200, "height": 90, "centerX": 1500, "centerY": 600, "magnification": 2}}
        )
        self.assertEqual(data.minimap.width, 200)
        self.assertAlmostEqual(data.minimap.scale, 4.0)
        self.assertFalse(data.minimap.has_canvas)

    def test_platform_lookup_helpers(self) -> None:
        data = MapLoader.from_dict(
            {
                "map_id": "9",
                "platforms": [
                    {"id": 0, "x1": 0, "y1": 400, "x2": 100, "y2": 400},
                    {"id": 1, "x1": 200, "y1": 300, "x2": 300, "y2": 300},
                ],
                "mobs": [{"id": 1, "x": 250, "y": 300}],
            }
        )
        self.assertEqual(data.platform_for_x(50).id, 0)
        self.assertEqual(data.mob_platforms(), (1,))
        self.assertEqual(data.nearest_platform(700, 320).id, 1)

    def test_demo_map_files_load(self) -> None:
        loader = MapLoader("data/maps")
        for map_id in ("100000000", "100000001"):
            data = loader.load(map_id)
            self.assertIsNotNone(data)
            assert data is not None
            self.assertTrue(data.platforms)
            self.assertTrue(data.minimap.canvas_path)
            self.assertTrue(os.path.isfile(data.minimap.canvas_path))


class OcrNormalizationTest(unittest.TestCase):
    def test_roman_and_spacing(self) -> None:
        self.assertEqual(normalize_map_title("  月下松林  II "), "月下松林 2")
        self.assertEqual(normalize_map_title("月下松林III"), "月下松林 3")
        self.assertEqual(normalize_map_title("月下松林l"), "月下松林 1")

    def test_variants_include_suffix_free_form(self) -> None:
        variants = title_variants("月下松林 II")
        self.assertIn("月下松林 2", variants)
        self.assertIn("月下松林", variants)

    def test_fuzzy_match_prefers_exact(self) -> None:
        candidates = {"1": ["月下松林", "月下松林 1"], "2": ["月下松林深处"]}
        scored = fuzzy_match_title("月下松林深处", candidates)
        self.assertEqual(scored[0][0], "2")
        self.assertAlmostEqual(scored[0][1], 1.0, places=3)

    def test_fuzzy_match_roman_alias(self) -> None:
        scored = fuzzy_match_title("月下松林 I", {"1": ["月下松林 1"], "2": ["月下松林深处"]})
        self.assertEqual(scored[0][0], "1")

    def test_no_match_below_threshold(self) -> None:
        self.assertEqual(fuzzy_match_title("完全不同的名字", {"1": ["月下松林"]}), [])


class RoiTest(unittest.TestCase):
    def test_clamp_roi_is_strict(self) -> None:
        x, y, w, h = clamp_roi((720, 1280, 3), {"nx": 0.9, "ny": 0.95, "nw": 0.5, "nh": 0.5})
        self.assertLessEqual(x + w, 1280)
        self.assertLessEqual(y + h, 720)

    def test_text_signature(self) -> None:
        blank = np.zeros((40, 200, 3), np.uint8)
        self.assertFalse(has_text_signature(blank))
        bright = blank.copy()
        bright[10:30, 20:180] = 255
        self.assertTrue(has_text_signature(bright, 0.02))


class ReaderTest(unittest.TestCase):
    def test_resolve_without_ocr_engine(self) -> None:
        class _Loader(MapLoader):
            def available_maps(self):
                return ["100000000"]

        loader = _Loader("data/maps")
        reader = MapReader(loader, aliases_path="config/map_ocr_aliases.json")
        match = reader.resolve("月下松林 II")
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.map_id, "100000000")

    def test_detect_without_ocr_returns_none(self) -> None:
        reader = MapReader(MapLoader("data/maps"))
        self.assertIsNone(reader.detect(np.zeros((720, 1280, 3), np.uint8)))


class OcrWorkerTest(unittest.TestCase):
    def test_submit_without_start_is_non_blocking(self) -> None:
        worker = OcrWorker("auto", max_hz=1.0)
        frame = np.zeros((20, 60, 3), np.uint8)
        self.assertFalse(worker.submit(frame))
        self.assertIsNone(worker.poll())
        self.assertGreaterEqual(worker.stats.dropped, 1)
        worker.stop()

    def test_stats_payload(self) -> None:
        payload = OcrWorker("auto").stats_dict()
        self.assertIn("ready", payload)
        self.assertFalse(payload["ready"])


class MinimapConfigTest(unittest.TestCase):
    def test_config_from_dict(self) -> None:
        config = MinimapConfig.from_dict({"roi": {"nx": 0.01, "ny": 0.02, "nw": 0.2, "nh": 0.1}, "template_threshold": 0.8})
        self.assertEqual(config.roi, (0.01, 0.02, 0.2, 0.1))
        self.assertAlmostEqual(config.template_threshold, 0.8)


if __name__ == "__main__":
    unittest.main()
