"""Demo: annotate a video and save the detections as JSON.

Run from the repository root:
python -m modules.SP07_vehicle_detection.src.run_video input.mp4
"""
import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone

import cv2

from .detector import VehicleDetector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--output", default="sp07_output.mp4")
    parser.add_argument("--json", default="sp07_detections.json")
    parser.add_argument("--conf", type=float, default=0.4)
    args = parser.parse_args()

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    detector = VehicleDetector(confidence=args.conf)

    records, frame_number = [], 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        timestamp = datetime.now(timezone.utc).isoformat()
        for det in detector.detect(frame, frame_number, timestamp):
            records.append(asdict(det))
            box = det.bounding_box
            top_left = (int(box.x1), int(box.y1))
            cv2.rectangle(frame, top_left, (int(box.x2), int(box.y2)), (0, 255, 0), 2)
            cv2.putText(frame, f"{det.vehicle_type} {det.confidence:.2f}",
                        (top_left[0], max(top_left[1] - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        writer.write(frame)
        frame_number += 1

    capture.release()
    writer.release()
    with open(args.json, "w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2)
    print(f"{frame_number} frames, {len(records)} detections")


if __name__ == "__main__":
    main()
