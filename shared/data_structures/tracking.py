from dataclasses import dataclass
from .detections import BoundingBox


@dataclass
class Track:
    tracking_id: str
    object_type: str
    frame_id: str
    timestamp: str
    bounding_box: BoundingBox
