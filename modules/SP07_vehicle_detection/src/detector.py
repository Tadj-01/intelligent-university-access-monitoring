"""SP07: vehicle detection and classification with a pretrained YOLO model."""
from shared.data_structures import BoundingBox, VehicleDetection

# COCO class ids used by the pretrained model
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class VehicleDetector:
    def __init__(self, weights="yolov8n.pt", confidence=0.4, model=None):
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if model is None:
            from ultralytics import YOLO  # imported only when a real model is needed
            model = YOLO(weights)
        self.model = model
        self.confidence = confidence

    def detect(self, image, frame_id, timestamp):
        """Return a list of VehicleDetection for one BGR image (OpenCV format)."""
        if image is None:
            raise ValueError("image is None")
        result = self.model.predict(
            image,
            conf=self.confidence,
            classes=list(VEHICLE_CLASSES),
            verbose=False,
        )[0]

        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            score = float(box.conf[0])
            if class_id not in VEHICLE_CLASSES or score < self.confidence:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            detections.append(
                VehicleDetection(
                    detection_id=f"{frame_id}-{len(detections)}",
                    frame_id=str(frame_id),
                    timestamp=timestamp,
                    bounding_box=BoundingBox(x1, y1, x2, y2),
                    vehicle_type=VEHICLE_CLASSES[class_id],
                    confidence=score,
                )
            )
        return detections
