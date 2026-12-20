"""SP1 end-to-end demonstration: input, ROIs, and motion status."""

import argparse
import os
import cv2

from .video_reader import read_frames, DEFAULT_VIDEO
from .motion import MotionDetector
from .roi_manager import load_rois, draw_rois, scale_rois, ROI_FILE
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "source",
        nargs="?",
        default=DEFAULT_VIDEO,
        help="video path, stream URL, or webcam index"
    )
    parser.add_argument("--camera-id", default="cam01")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--rois", default=ROI_FILE)
    parser.add_argument("--all-frame-motion", action="store_true",
                        help="ignore saved ROIs and analyze the full frame")
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    size = (args.width, args.height) if args.width and args.height else None

    regions = []
    if not args.all_frame_motion and os.path.isfile(args.rois):
        data = load_rois(args.rois)
        if data["camera_id"] != args.camera_id:
            raise ValueError(f"ROI camera_id is {data['camera_id']!r}, not {args.camera_id!r}")
        regions = scale_rois(data, size) if size else data["regions"]
        print("Loaded ROIs:", [region["name"] for region in regions])
    detector = MotionDetector(regions=regions)

    try:
        for frame in read_frames(source, args.camera_id, size, args.fps):
            detector.update(frame)
            image = draw_rois(frame.image.copy(), regions)
            label = "MOTION" if frame.has_motion else "NO MOTION"
            color = (0, 220, 0) if frame.has_motion else (0, 0, 255)
            cv2.putText(image, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, color, 2)
            details = (f"{frame.camera_id} frame={frame.frame_id} "
                       f"source={frame.source_frame_id} t={frame.timestamp:.2f}s "
                       f"{image.shape[1]}x{image.shape[0]} "
                       f"flow={detector.smooth_speed:.3f}")
            cv2.putText(image, details, (10, 58), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1)
            cv2.imshow("SP1 video input and preprocessing", image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
