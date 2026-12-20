
"""Lucas-Kanade optical flow tracking."""

import cv2
import numpy as np

from .video_reader import read_frames, DEFAULT_VIDEO

VIDEO_PATH = DEFAULT_VIDEO
DISPLAY_SCALE = 0.8
MAX_POINTS = 150
MIN_POINTS = 30
REDETECT_EVERY = 30

# Shi-Tomasi corner detection
feature_params = dict(
    maxCorners=MAX_POINTS,
    qualityLevel=0.3,
    minDistance=7,
    blockSize=7
)

# Lucas-Kanade parameters
lk_params = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        10,
        0.03
    )
)


def detect_points(gray):
    return cv2.goodFeaturesToTrack(gray, mask=None, **feature_params)


if __name__ == "__main__":
    prev_gray = None
    points = None
    trails = None
    colors = np.random.randint(0, 255, (MAX_POINTS * 5, 3)).tolist()

    for f in read_frames(VIDEO_PATH):
        gray = cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY)

        if prev_gray is None:
            points = detect_points(gray)
            trails = np.zeros_like(f.image)
            prev_gray = gray
            continue

        if points is None or len(points) < MIN_POINTS or f.frame_id % REDETECT_EVERY == 0:
            points = detect_points(prev_gray)
            trails = np.zeros_like(f.image)

        if points is not None and len(points) > 0:
            new_points, status, err = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, points, None, **lk_params
            )

            if new_points is not None and status is not None:
                good_new = new_points[status.flatten() == 1]
                good_old = points[status.flatten() == 1]

                output = f.image.copy()

                for i, (new, old) in enumerate(zip(good_new, good_old)):
                    a, b = new.ravel().astype(int)
                    c, d = old.ravel().astype(int)
                    col = colors[i % len(colors)]
                    trails = cv2.line(trails, (a, b), (c, d), col, 2)
                    output = cv2.circle(output, (a, b), 4, col, -1)

                output = cv2.add(output, trails)
                points = good_new.reshape(-1, 1, 2)

                cv2.putText(
                    output, f"tracked points: {len(points)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                )
                output = cv2.resize(
                    output, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE
                )
                cv2.imshow("Block 5 - Lucas-Kanade", output)

        prev_gray = gray

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()
