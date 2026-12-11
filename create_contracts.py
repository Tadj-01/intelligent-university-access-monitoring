
from pathlib import Path

files = {
    "shared/__init__.py": "",
    
    "shared/data_structures/__init__.py": """
from .events import SystemEvent
from .detections import BoundingBox, PersonDetection, VehicleDetection
from .tracking import Track
from .authorization import AuthorizationResult

__all__ = [
    "SystemEvent",
    "BoundingBox",
    "PersonDetection",
    "VehicleDetection",
    "Track",
    "AuthorizationResult",
]
""",

    "shared/data_structures/events.py": """
from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class SystemEvent:
    event_id: str
    event_type: str
    timestamp: str
    source_module: str
    data: dict[str, Any]

    def to_dict(self):
        return asdict(self)
""",

    "shared/data_structures/detections.py": """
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
""",

    "shared/data_structures/tracking.py": """
from dataclasses import dataclass
from .detections import BoundingBox


@dataclass
class Track:
    tracking_id: str
    object_type: str
    frame_id: str
    timestamp: str
    bounding_box: BoundingBox
""",

    "shared/data_structures/authorization.py": """
from dataclasses import dataclass
from typing import Optional


@dataclass
class AuthorizationResult:
    subject_id: str
    subject_type: str
    authorized: bool
    timestamp: str
    reason: Optional[str] = None
"""
}

for filename, content in files.items():
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")

print(f"Successfully created {len(files)} shared files.")
