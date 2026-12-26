"""Precision, recall and confusion matrix against YOLO-format annotations.

Labels: one .txt per image, lines "class x_center y_center width height"
(normalised), using COCO ids: 2 car, 3 motorcycle, 5 bus, 7 truck.

python -m modules.SP07_vehicle_detection.src.evaluate images_dir labels_dir
"""
import argparse
from pathlib import Path

from .detector import VEHICLE_CLASSES, VehicleDetector

NAMES = list(VEHICLE_CLASSES.values()) + ["background"]


def iou(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def update_matrix(matrix, truths, predictions, threshold=0.5):
    """matrix[true][predicted]; truths and predictions are (name, box) pairs."""
    pairs = sorted(
        ((iou(t[1], p[1]), i, j) for i, t in enumerate(truths)
         for j, p in enumerate(predictions)),
        reverse=True,
    )
    used_truths, used_predictions = set(), set()
    for score, i, j in pairs:
        if score < threshold or i in used_truths or j in used_predictions:
            continue
        used_truths.add(i)
        used_predictions.add(j)
        matrix[NAMES.index(truths[i][0])][NAMES.index(predictions[j][0])] += 1
    background = NAMES.index("background")
    for i, truth in enumerate(truths):
        if i not in used_truths:  # missed vehicle
            matrix[NAMES.index(truth[0])][background] += 1
    for j, prediction in enumerate(predictions):
        if j not in used_predictions:  # false alarm
            matrix[background][NAMES.index(prediction[0])] += 1


def precision_recall(matrix):
    scores = {}
    for k, name in enumerate(NAMES[:-1]):
        correct = matrix[k][k]
        predicted = sum(row[k] for row in matrix)
        actual = sum(matrix[k])
        scores[name] = (correct / predicted if predicted else None,
                        correct / actual if actual else None)
    return scores


def read_labels(path, width, height):
    truths = []
    if not path.exists():
        return truths
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        class_id, xc, yc, w, h = line.split()[:5]
        if int(class_id) not in VEHICLE_CLASSES:
            continue
        xc, w = float(xc) * width, float(w) * width
        yc, h = float(yc) * height, float(h) * height
        truths.append((VEHICLE_CLASSES[int(class_id)],
                       (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)))
    return truths


def main():
    import cv2

    parser = argparse.ArgumentParser()
    parser.add_argument("images")
    parser.add_argument("labels")
    parser.add_argument("--conf", type=float, default=0.4)
    args = parser.parse_args()

    detector = VehicleDetector(confidence=args.conf)
    matrix = [[0] * len(NAMES) for _ in NAMES]
    images = [p for p in sorted(Path(args.images).iterdir())
              if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not images:
        raise SystemExit("No images found")

    for path in images:
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        truths = read_labels(Path(args.labels) / f"{path.stem}.txt", width, height)
        predictions = [
            (d.vehicle_type, (d.bounding_box.x1, d.bounding_box.y1,
                              d.bounding_box.x2, d.bounding_box.y2))
            for d in detector.detect(image, path.stem, "")
        ]
        update_matrix(matrix, truths, predictions)

    for name, (precision, recall) in precision_recall(matrix).items():
        p = "n/a" if precision is None else f"{precision:.2f}"
        r = "n/a" if recall is None else f"{recall:.2f}"
        print(f"{name:12} precision={p}  recall={r}")
    print("\nConfusion matrix (rows = truth, columns = prediction)")
    print(" " * 12 + "".join(f"{n:>12}" for n in NAMES))
    for name, row in zip(NAMES, matrix):
        print(f"{name:12}" + "".join(f"{v:>12}" for v in row))


if __name__ == "__main__":
    main()
