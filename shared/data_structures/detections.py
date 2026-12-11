from dataclasses import dataclass


@dataclass
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class PersonDetection:
    detection_id: str
    frame_id: str
    timestamp: str
    bounding_box: BoundingBox
    confidence: float


@dataclass
class VehicleDetection:
    detection_id: str
    frame_id: str
    timestamp: str
    bounding_box: BoundingBox
    vehicle_type: str
    confidence: float
