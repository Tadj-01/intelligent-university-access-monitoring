

"""SP1 - Interactive ROI manager with custom region names."""

import json
import os
from pathlib import Path

import cv2
import numpy as np

from .video_reader import read_frames, DEFAULT_VIDEO

ROI_FILE = str(Path(__file__).resolve().parents[1] / "data" / "rois.json")

def _validate_roi_data(data):
    if not isinstance(data, dict):
        raise ValueError("ROI JSON root must be an object")

    if not isinstance(data.get("camera_id"), str) or not data["camera_id"]:
        raise ValueError("Invalid camera_id")

    size = data.get("frame_size")
    if (not isinstance(size, list) or len(size) != 2
            or any(not isinstance(v, int) or v <= 0 for v in size)):
        raise ValueError("Invalid frame_size")

    regions = data.get("regions")
    if not isinstance(regions, list):
        raise ValueError("regions must be a list")

    names = set()

    for index, region in enumerate(regions):
        if not isinstance(region, dict):
            raise ValueError(f"Invalid region {index}")

        name = region.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Region {index} needs a name")

        if name.strip().lower() in names:
            raise ValueError(f"Duplicate ROI name: {name}")

        names.add(name.strip().lower())

        if region.get("type", "polygon") != "polygon":
            raise ValueError("Only polygon ROIs are supported")

        points = region.get("points")
        if not isinstance(points, list) or len(points) < 3:
            raise ValueError(f"ROI {name} needs at least 3 points")

        for point in points:
            if (not isinstance(point, (list, tuple))
                    or len(point) != 2
                    or any(not isinstance(v, (int, float)) for v in point)):
                raise ValueError(f"Invalid points in ROI {name}")


def save_rois(path, camera_id, frame_size, regions):
    data = {
        "camera_id": camera_id,
        "frame_size": list(frame_size),
        "regions": regions
    }

    _validate_roi_data(data)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    temporary = path + ".tmp"

    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    os.replace(temporary, path)


def load_rois(path):
    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    _validate_roi_data(data)
    return data


def draw_rois(image, regions):
    output = image.copy()

    for region in regions:
        points = np.asarray(region["points"], dtype=np.int32)

        cv2.polylines(
            output, [points], True, (0, 255, 255), 2
        )

        x, y = points[0]

        cv2.putText(
            output,
            region["name"],
            (int(x), max(20, int(y) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

    return output


def point_in_roi(region, x, y):
    points = np.asarray(region["points"], dtype=np.float32)

    return cv2.pointPolygonTest(
        points, (float(x), float(y)), False
    ) >= 0


def roi_mask(regions, frame_size):
    width, height = frame_size

    mask = np.zeros((height, width), dtype=np.uint8)

    if not regions:
        mask[:] = 255
        return mask

    for region in regions:
        points = np.asarray(region["points"], dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)

    return mask


def scale_rois(data, new_size):
    _validate_roi_data(data)

    old_w, old_h = data["frame_size"]
    new_w, new_h = new_size

    if new_w <= 0 or new_h <= 0:
        raise ValueError("Invalid new dimensions")

    sx = new_w / old_w
    sy = new_h / old_h

    return [
        {
            **region,
            "points": [
                [round(x * sx), round(y * sy)]
                for x, y in region["points"]
            ]
        }
        for region in data["regions"]
    ]


def select_rois(image, camera_id="cam01", output_path=ROI_FILE):
    regions = []
    current = []

    height, width = image.shape[:2]
    window = "SP1 - ROI Manager"

    print("\n========== SP1 ROI MANAGER ==========")
    print("Draw and name your entrance zones.")
    print("====================================\n")

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append([x, y])

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    try:
        while True:
            canvas = draw_rois(image, regions)

            for point in current:
                cv2.circle(canvas, tuple(point), 5, (0, 0, 255), -1)

            if len(current) >= 2:
                cv2.polylines(
                    canvas,
                    [np.asarray(current, dtype=np.int32)],
                    False,
                    (0, 0, 255),
                    2
                )

            instructions = (
                "CLICK: points | N: finish/name ROI | "
                "U: undo | S: save | Q: quit"
            )

            cv2.putText(
                canvas,
                instructions,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            cv2.imshow(window, canvas)

            key = cv2.waitKey(20) & 0xFF

            # Undo last point
            if key == ord("u"):
                if current:
                    current.pop()
                    print("Last point removed.")

            # Finish polygon and give it a custom name
            elif key == ord("n"):

                if len(current) < 3:
                    print("Add at least 3 points first.")
                    continue

                cv2.destroyWindow(window)

                while True:
                    name = input(
                        "\nEnter ROI name "
                        "(e.g. pedestrian_entrance): "
                    ).strip()

                    if not name:
                        print("Name cannot be empty.")
                        continue

                    if any(
                        r["name"].lower() == name.lower()
                        for r in regions
                    ):
                        print("This name already exists.")
                        continue

                    break

                regions.append({
                    "name": name,
                    "type": "polygon",
                    "points": current.copy()
                })

                current.clear()

                print(f"ROI '{name}' added successfully!")

                cv2.namedWindow(window)
                cv2.setMouseCallback(window, on_mouse)

            # Save all named regions
            elif key == ord("s"):

                save_rois(
                    output_path,
                    camera_id,
                    (width, height),
                    regions
                )

                print("\n========== SAVED ROIS ==========")

                for region in regions:
                    print(f"- {region['name']}")

                print(f"\nSaved to: {output_path}")

                return regions

            # Quit without saving
            elif key == ord("q"):
                print("ROI manager closed.")
                return regions

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":

    first = next(read_frames(DEFAULT_VIDEO), None)

    if first is None:
        raise RuntimeError(
            f"No frames found in {DEFAULT_VIDEO}"
        )

    select_rois(
        first.image,
        first.camera_id
    )
