# Vehicle Detection (SP07)

Detects vehicles (car, motorcycle, bus, truck) with a pretrained YOLOv8n model.

## Input / Output
- Input: BGR image, frame_id, timestamp (a shared Frame type is not defined yet).
- Output: list of `VehicleDetection` from `shared/data_structures`.
- An empty list means no vehicle was found.

## Usage (from the repository root)
    pip install -r modules/SP07_vehicle_detection/requirements.txt
    python -m pytest modules/SP07_vehicle_detection/tests
    python -m modules.SP07_vehicle_detection.src.run_video input.mp4
    python -m modules.SP07_vehicle_detection.src.evaluate images_dir labels_dir

The model weights are downloaded on first run. Do not commit them.

## Limitations
Accuracy has not yet been measured on university footage. Expect errors with
distance, low light, occlusion, and between trucks, buses and large cars.
## Evaluation
YOLOv8n, confidence 0.4, IoU 0.5, on 20 frames from one public traffic video,
annotated manually with makesense.ai.

| Class | Ground truth | Correct | Precision | Recall |
|-------|-------------|---------|-----------|--------|
| car   | 142 | 80 | 0.92 | 0.56 |
| bus   | 26  | 21 | 1.00 | 0.81 |
| truck | 16  | 0  | n/a  | 0.00 |
| all   | 184 | 101 | 0.94 | 0.55 |

No motorcycles appear in the sample. There were 7 false positives (all "car")
and no confusion between vehicle classes.

Analysis: most errors are missed vehicles, probably the distant, small or
partly hidden ones. Possible improvements: a lower confidence threshold, a
larger model (yolov8s) or a larger input size.

Limits: the frames come from a single video and show many of the same
vehicles, so these figures do not represent performance at the university.