
import os
import tempfile
import unittest
import numpy as np

from modules.SP01_video_input.src.frame import Frame
from modules.SP01_video_input.src.video_reader import read_frames
from modules.SP01_video_input.src.motion import MotionDetector
from modules.SP01_video_input.src.roi_manager import (
    save_rois,
    load_rois,
    point_in_roi,
    scale_rois,
    roi_mask,
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO = os.path.join(BASE, "data", "vtest.avi")


class TestFrameReader(unittest.TestCase):
    def test_frame_contract(self):
        frame = next(read_frames(VIDEO, camera_id="camX"))
        self.assertEqual(
            (frame.frame_id, frame.timestamp, frame.camera_id),
            (0, 0, "camX")
        )
        self.assertEqual(frame.image.ndim, 3)
        self.assertEqual(frame.source_frame_id, 0)
        self.assertGreater(frame.source_fps, 0)

    def test_resize(self):
        frame = next(read_frames(VIDEO, size=(320, 240)))
        self.assertEqual(frame.image.shape[:2], (240, 320))

    def test_fps_sampling_preserves_source_time(self):
        frames = list(read_frames(VIDEO, target_fps=1))[:3]
        self.assertGreaterEqual(len(frames), 2)
        self.assertGreaterEqual(
            frames[1].timestamp - frames[0].timestamp, 0.9
        )
        self.assertGreater(
            frames[1].source_frame_id, frames[0].source_frame_id
        )

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            next(read_frames(VIDEO, size=(0, 240)))
        with self.assertRaises(ValueError):
            next(read_frames(VIDEO, target_fps=0))

    def test_bad_source(self):
        with self.assertRaises(IOError):
            next(read_frames(os.path.join(BASE, "missing.avi")))


class TestROI(unittest.TestCase):
    def setUp(self):
        self.region = {
            "name": "entrance",
            "type": "polygon",
            "points": [[10, 10], [30, 10], [30, 30], [10, 30]]
        }

    def test_point_in_out(self):
        self.assertTrue(point_in_roi(self.region, 20, 20))
        self.assertFalse(point_in_roi(self.region, 50, 50))

    def test_save_load_and_scale(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "nested", "rois.json")
            save_rois(path, "cam01", (100, 100), [self.region])
            data = load_rois(path)
            self.assertEqual(data["camera_id"], "cam01")
            scaled = scale_rois(data, (200, 200))
            self.assertEqual(scaled[0]["points"][0], [20, 20])

    def test_roi_mask(self):
        mask = roi_mask([self.region], (50, 50))
        self.assertEqual(mask.shape, (50, 50))
        self.assertEqual(mask[20, 20], 255)
        self.assertEqual(mask[40, 40], 0)

    def test_empty_rois_means_full_frame(self):
        self.assertTrue(np.all(roi_mask([], (20, 10)) == 255))


class TestMotion(unittest.TestCase):
    def test_motion_flag_is_boolean(self):
        detector = MotionDetector()
        for index, frame in enumerate(
            read_frames(VIDEO, size=(320, 240))
        ):
            detector.update(frame)
            self.assertIsInstance(frame.has_motion, bool)
            if index >= 10:
                break

    def test_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            MotionDetector(t_on=0.1, t_off=0.2)


if __name__ == "__main__":
    unittest.main()
