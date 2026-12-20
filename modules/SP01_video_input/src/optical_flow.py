
"""Dense optical flow computation and visualization."""

import cv2
import numpy as np

from .video_reader import read_frames, DEFAULT_VIDEO

VIDEO_PATH = DEFAULT_VIDEO
DISPLAY_SCALE = 0.6
SPEED_SCALE = 25


def compute_flow(prev_gray, curr_gray):
    """Dense optical flow (Farneback).
    Returns an array of shape (H, W, 2): flow[y, x] = (dx, dy).
    """
    return cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )


def flow_to_bgr(flow):
    """Convert a flow field to a color image.
    Hue = direction of movement, brightness = speed.
    """
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag * SPEED_SCALE, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


if __name__ == "__main__":
    prev_gray = None

    for f in read_frames(VIDEO_PATH):
        gray = cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            flow = compute_flow(prev_gray, gray)
            flow_img = flow_to_bgr(flow)

            both = np.hstack((f.image, flow_img))
            both = cv2.resize(
                both, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE
            )
            cv2.imshow("Block 3 - video | optical flow", both)

        prev_gray = gray

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()
