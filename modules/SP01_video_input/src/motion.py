"""ROI-aware global motion estimation using Farneback dense optical flow."""
from collections import deque
import cv2
import numpy as np
from .optical_flow import compute_flow
from .roi_manager import roi_mask


class MotionDetector:
    """Smooth flow magnitude and use hysteresis to reduce state flicker.

    regions are polygons in the input frame's coordinate system. With no
    regions, the complete frame is analyzed.
    """
    def __init__(self, window=5, t_on=0.18, t_off=0.14,
                 flow_size=(320, 240), regions=None):
        if window < 1:
            raise ValueError("window must be at least 1")
        if t_on < t_off or t_off < 0:
            raise ValueError("thresholds must satisfy t_on >= t_off >= 0")
        if len(flow_size) != 2 or min(flow_size) <= 0:
            raise ValueError("flow_size must contain positive dimensions")
        self.history = deque(maxlen=window)
        self.t_on, self.t_off = float(t_on), float(t_off)
        self.flow_size = tuple(flow_size)
        self.regions = regions or []
        self.prev_gray = None
        self.mask = None
        self.state = False
        self.speed = 0.0
        self.smooth_speed = 0.0

    def update(self, frame):
        small = cv2.resize(frame.image, self.flow_size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.mask is None:
            self.mask = roi_mask(self.regions, (frame.image.shape[1], frame.image.shape[0]))
            self.mask = cv2.resize(self.mask, self.flow_size, interpolation=cv2.INTER_NEAREST)

        if self.prev_gray is None:
            frame.has_motion = False
        else:
            flow = compute_flow(self.prev_gray, gray)
            magnitude = cv2.magnitude(flow[..., 0], flow[..., 1])
            selected = magnitude[self.mask > 0]
            self.speed = float(selected.mean()) if selected.size else 0.0
            self.history.append(self.speed)
            self.smooth_speed = float(np.mean(self.history))
            if not self.state and self.smooth_speed >= self.t_on:
                self.state = True
            elif self.state and self.smooth_speed <= self.t_off:
                self.state = False
            frame.has_motion = self.state
        self.prev_gray = gray
        return frame
