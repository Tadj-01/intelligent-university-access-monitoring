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
