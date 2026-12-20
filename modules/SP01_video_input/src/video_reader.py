"""Video/file/webcam reader that yields the shared SP1 Frame object."""
import cv2
from pathlib import Path
from .frame import Frame
DEFAULT_VIDEO = str(Path(__file__).resolve().parents[1] / "data" / "vtest.avi")
def read_frames(source, camera_id="cam01", size=None, target_fps=None):
    """Yield Frame objects from a path, camera index, or OpenCV stream.

    Args:
        source: video filename, URL, or webcam index (usually 0).
        camera_id: stable camera identifier shared with downstream teams.
        size: optional (width, height); None preserves source dimensions.
        target_fps: optional output sampling rate. Must be positive and no
            greater than the source FPS. Source timestamps are preserved.

    The capture is released even when the caller stops iteration early.
    """
    if not camera_id or not isinstance(camera_id, str):
        raise ValueError("camera_id must be a non-empty string")
    if size is not None:
        if (not isinstance(size, (tuple, list)) or len(size) != 2
                or any(not isinstance(v, int) or v <= 0 for v in size)):
            raise ValueError("size must be (positive_width, positive_height)")
    if target_fps is not None and target_fps <= 0:
        raise ValueError("target_fps must be greater than zero")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Cannot open video source: {source}")

    try:
        reported_fps = float(cap.get(cv2.CAP_PROP_FPS))
        source_fps = reported_fps if reported_fps > 0 else 25.0
        if target_fps is not None and target_fps > source_fps + 1e-6:
            raise ValueError(
                f"target_fps ({target_fps}) cannot exceed source FPS ({source_fps:.2f})"
            )

        source_index = 0
        output_id = 0
        next_time = 0.0
        interval = (1.0 / target_fps) if target_fps is not None else None

        while True:
            ok, image = cap.read()
            if not ok:
                break
            timestamp = source_index / source_fps

            if interval is None or timestamp + 1e-9 >= next_time:
                if size is not None:
                    image = cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)
                yield Frame(
                    image=image,
                    frame_id=output_id,
                    timestamp=timestamp,
                    camera_id=camera_id,
                    source_frame_id=source_index,
                    source_fps=source_fps,
                )
                output_id += 1
                if interval is not None:
                    next_time += interval
            source_index += 1
    finally:
        cap.release()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Display frames from a video or webcam")
    parser.add_argument(
        "source",
        nargs="?",
        default=DEFAULT_VIDEO,
        help="video path, stream URL, or webcam index (e.g. 0)"
    )
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--camera-id", default="cam01")
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    size = (args.width, args.height) if args.width and args.height else None
    try:
        for frame in read_frames(source, args.camera_id, size, args.fps):
            cv2.putText(frame.image,
                        f"{frame.camera_id} | frame={frame.frame_id} | t={frame.timestamp:.2f}s",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("SP1 video input - press q to quit", frame.image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()
