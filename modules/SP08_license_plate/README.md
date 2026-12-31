# SP8: License Plate Reading

`Finds a license plate in a video frame and reads its text. Bicubic enlargement is optional (off by default).`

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

| Field                          | Meaning                                                                    |
| ------------------------------ | -------------------------------------------------------------------------- |
| `frame`                      | Full image (OpenCV, BGR), from SP1                                         |
| `frame_id`, `detection_id` | Strings, from SP7                                                          |
| `vehicle_box`                | Optional `BoundingBox` from SP7. Without it, the whole image is searched |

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
| ------------- | ----- | ------- | --------- | ------ |
| 34            | 38    | 26      | 0.68      | 0.76   |

Some "false positives" were real plates that the dataset had not marked (seen in Cars122 and Cars124), so precision may be underestimated.

**Plate reading**, using the dataset's plate boxes on the first 30 images. 24 of 34 plates were evaluated; 10 were excluded as unreadable or not a plate number. Reference texts were transcribed with AI assistance from the plate crops.

|                     | Exact      | Character similarity | Wrong with confidence >= 0.5 |
| ------------------- | ---------- | -------------------- | ---------------------------- |
| Without enhancement | 9/24 (38%) | 79%                  | 9                            |
| Bicubic x3          | 7/24 (29%) | 80%                  | 11                           |

Bicubic enlargement showed no clear benefit on this small sample.

## Limitations

- Reading accuracy is low, and confidence alone does not show whether a reading is correct.
- Excluding unreadable plates makes the results look better than on all plates.
- Not tested on Algerian plates or university cameras.
- EasyOCR is set to Latin letters and digits only.
