# SP8: License Plate Reading

Finds a license plate in a video frame, enlarges it and reads its text.

**Chain:** SP1 (frame) → SP7 (vehicle box) → **SP8** → SP10 (authorization)

## Installation

From the project root:

```bash
pip install -r modules/SP08_license_plate/requirements.txt
```

The models are downloaded the first time the code runs.

## Usage

The project root (for `shared`) and `modules/SP08_license_plate/src` must be on the Python path.

```python
import cv2
from reader import PlateReader

reader = PlateReader(threshold=0.5, enhance=True)
frame = cv2.imread("car.png")
result = reader.read(frame, frame_id="1", detection_id="1")
print(result)
```

## Input

| Field | Meaning |
|---|---|
| `frame` | Full image (OpenCV, BGR), from SP1 |
| `frame_id`, `detection_id` | Strings, from SP7 |
| `vehicle_box` | Optional `BoundingBox` from SP7. Without it, the whole image is searched |

SP7 does not send the image, so the integration code must pass the matching frame.

## Output

`PlateReading`: `text`, `confidence` (OCR, lowest part), `bounding_box` (full frame), `frame_id`, `detection_id`, `uncertain` (no text, or confidence below the threshold).

`read` returns `None` when no plate is found. If there are several plates, only the one with the highest detection confidence is read.

## Tests

```bash
python modules/SP08_license_plate/tests/test_reader.py
```

The 5 tests use fake models. They check the class logic, not accuracy.

## Results

Dataset: Kaggle `andrewmvd/car-plate-detection` (not included in this repository).

**Plate detection**, first 30 images, match if IoU ≥ 0.5:

| Marked plates | Found | Correct | Precision | Recall |
|---|---|---|---|---|
| 34 | 38 | 26 | 0.68 | 0.76 |

Some "false positives" were real plates that the dataset had not marked (seen in Cars122 and Cars124), so precision may be underestimated.

**Enhancement (bicubic x3)**, early check on 4 plates only: exactly correct readings were 2/4 without enhancement and 1/4 with it. This sample is too small to draw a conclusion.

## Limitations

- Reading accuracy has not yet been measured on a larger set.
- A wrong reading can still have a high confidence (0.83 in one test).
- Not tested on Algerian plates or university cameras.
- EasyOCR is set to Latin letters and digits only.
