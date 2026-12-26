from types import SimpleNamespace

import pytest

from modules.SP07_vehicle_detection.src.detector import VehicleDetector
from modules.SP07_vehicle_detection.src.evaluate import (
    NAMES, precision_recall, update_matrix)


class FakeModel:
    def __init__(self, boxes):
        self.boxes = boxes

    def predict(self, image, **kwargs):
        return [SimpleNamespace(boxes=self.boxes)]


def box(class_id, score):
    return SimpleNamespace(cls=[class_id], conf=[score], xyxy=[[1, 2, 30, 40]])


def test_keeps_only_confident_vehicles():
    model = FakeModel([box(2, 0.9), box(0, 0.9), box(7, 0.1)])
    result = VehicleDetector(model=model).detect("image", 5, "t")
    assert [d.vehicle_type for d in result] == ["car"]
    assert result[0].frame_id == "5"
    assert result[0].detection_id == "5-0"


def test_empty_frame_and_missing_image():
    detector = VehicleDetector(model=FakeModel([]))
    assert detector.detect("image", 1, "t") == []
    with pytest.raises(ValueError):
        detector.detect(None, 1, "t")


def test_metrics():
    matrix = [[0] * len(NAMES) for _ in NAMES]
    truths = [("car", (0, 0, 10, 10)), ("bus", (20, 20, 30, 30))]
    predictions = [("car", (0, 0, 10, 10)), ("truck", (20, 20, 30, 30)),
                   ("car", (50, 50, 60, 60))]
    update_matrix(matrix, truths, predictions)
    scores = precision_recall(matrix)
    assert scores["car"] == (0.5, 1.0)
    assert scores["bus"] == (None, 0.0)
