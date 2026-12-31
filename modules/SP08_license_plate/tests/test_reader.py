"""Tests for PlateReader. Fake models are used, so no download is needed."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

MODULE = Path(__file__).resolve().parents[1]   # SP08_license_plate
sys.path.append(str(MODULE / "src"))
sys.path.append(str(MODULE.parents[1]))        # project root, for "shared"

import reader
from shared.data_structures.detections import BoundingBox


class PlateReaderTest(unittest.TestCase):
    def setUp(self):
        with patch.object(reader, "create_detector"), \
             patch.object(reader.easyocr, "Reader"):
            self.reader = reader.PlateReader()
        self.frame = np.zeros((100, 200, 3), dtype=np.uint8)

    def fake(self, box, words):
        found = SimpleNamespace(confidence=0.9, bounding_box=box)
        self.reader.detector.predict.return_value = [found]
        self.reader.ocr.readtext.return_value = [(None, t, c) for t, c in words]

    def read(self, vehicle_box=None):
        return self.reader.read(self.frame, "f1", "d1", vehicle_box)

    def test_good_reading(self):
        self.fake(BoundingBox(10, 10, 60, 30), [("HR26", 0.9), ("BC5514", 0.8)])
        result = self.read()
        self.assertEqual(result.text, "HR26BC5514")
        self.assertEqual(result.confidence, 0.8)
        self.assertFalse(result.uncertain)

    def test_low_confidence_is_uncertain(self):
        self.fake(BoundingBox(10, 10, 60, 30), [("55550", 0.4)])
        self.assertTrue(self.read().uncertain)

    def test_empty_text_is_uncertain(self):
        self.fake(BoundingBox(10, 10, 60, 30), [])
        self.assertTrue(self.read().uncertain)

    def test_no_plate_returns_none(self):
        self.reader.detector.predict.return_value = []
        self.assertIsNone(self.read())

    def test_position_is_given_in_full_frame(self):
        self.fake(BoundingBox(10, 10, 60, 30), [("A1", 0.9)])
        result = self.read(BoundingBox(50, 20, 180, 90))
        self.assertEqual(result.bounding_box, BoundingBox(60, 30, 110, 50))


if __name__ == "__main__":
    unittest.main()
