"""SP8: license plate reading."""

from dataclasses import dataclass
from typing import Optional

import cv2
import easyocr
from open_image_models import create_detector

from shared.data_structures.detections import BoundingBox

ALLOWED_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


@dataclass
class PlateReading:
    """Result sent to SP10."""

    text: str
    confidence: float          # OCR confidence, from 0 to 1
    bounding_box: BoundingBox  # plate position in the full frame
    frame_id: str
    detection_id: str          # vehicle detection from SP7
    uncertain: bool


class PlateReader:
    """Find a license plate in an image and read its text."""

    def __init__(self, threshold: float = 0.5, enhance: bool = False):
        self.threshold = threshold
        self.enhance = enhance
        # Models are loaded once, then reused for every image
        self.detector = create_detector("yolo-v9-t-384-license-plate-end2end")
        self.ocr = easyocr.Reader(["en"])

    def read(
        self,
        frame,
        frame_id: str,
        detection_id: str,
        vehicle_box: Optional[BoundingBox] = None,
    ) -> Optional[PlateReading]:
        """Return the plate reading, or None if no plate is found.

        frame: full image (OpenCV, BGR).
        vehicle_box: box from SP7. If None, search the whole image.
        """
        if vehicle_box is None:
            height, width = frame.shape[:2]
            vehicle_box = BoundingBox(0, 0, width, height)

        vehicle, left, top = self._crop(frame, vehicle_box)
        if vehicle.size == 0:
            return None

        detections = self.detector.predict(vehicle)
        if not detections:
            return None

        # If there are several plates, keep the one the detector trusts most
        best = max(detections, key=lambda d: d.confidence).bounding_box

        # Convert the position from the vehicle crop to the full frame
        plate_box = BoundingBox(
            best.x1 + left, best.y1 + top, best.x2 + left, best.y2 + top
        )

        plate, _, _ = self._crop(frame, plate_box)
        if plate.size == 0:
            return None

        if self.enhance:
            plate = self._enhance(plate)

        text, confidence = self._read_text(plate)
        return PlateReading(
            text=text,
            confidence=confidence,
            bounding_box=plate_box,
            frame_id=frame_id,
            detection_id=detection_id,
            uncertain=not text or confidence < self.threshold,
        )

    @staticmethod
    def _crop(image, box: BoundingBox):
        """Cut a box out of an image. Also return its top-left corner."""
        height, width = image.shape[:2]
        x1, y1 = max(0, int(box.x1)), max(0, int(box.y1))
        x2 = max(x1, min(width, int(box.x2)))
        y2 = max(y1, min(height, int(box.y2)))
        return image[y1:y2, x1:x2], x1, y1

    @staticmethod
    def _enhance(plate):
        """Enlarge the plate 3 times (bicubic)."""
        return cv2.resize(plate, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    def _read_text(self, plate):
        """Return (text, confidence). The weakest part sets the confidence."""
        results = self.ocr.readtext(plate, allowlist=ALLOWED_CHARACTERS)
        text = "".join(part[1] for part in results)
        confidence = min((part[2] for part in results), default=0.0)
        return text, float(confidence)
