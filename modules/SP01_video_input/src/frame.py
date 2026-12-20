"""Shared frame contract for SP1 and downstream modules."""
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class Frame:
    """One decoded BGR video frame.

    frame_id is sequential in the emitted stream; source_frame_id is the
    original position in the source video. timestamp is seconds from source start.
    """
    image: np.ndarray
    frame_id: int
    timestamp: float
    camera_id: str
    has_motion: Optional[bool] = None
    source_frame_id: Optional[int] = None
    source_fps: Optional[float] = None

    def __post_init__(self):
        if not isinstance(self.image, np.ndarray) or self.image.ndim != 3:
            raise ValueError("image must be a 3-dimensional BGR NumPy array")
        if self.image.shape[2] != 3:
            raise ValueError("image must have exactly 3 BGR channels")
        if self.frame_id < 0:
            raise ValueError("frame_id must be non-negative")
        if self.timestamp < 0:
            raise ValueError("timestamp must be non-negative")
        if not self.camera_id:
            raise ValueError("camera_id must not be empty")
