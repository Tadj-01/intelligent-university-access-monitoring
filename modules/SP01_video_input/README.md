# SP1 — Video Input and Preprocessing

SP1 provides video frames to the other teams using a shared `Frame` data contract. It supports video files, webcam indices and OpenCV-compatible stream URLs, optional resizing, output-FPS sampling, polygon regions of interest (ROIs), and optional motion estimation with Farneback dense optical flow.

## Install

```bash
python -m pip install -r requirements.txt
```

## Quick start

Run commands from this directory:

```bash
# Define polygon ROIs on the sample video
python roi_manager.py

# Run the complete demo
python demo.py

# Use webcam 0
python demo.py 0 --camera-id cam01

# Choose output resolution and sampling FPS
python demo.py data/vtest.avi --width 640 --height 480 --fps 10

# Analyze the full frame instead of saved ROIs
python demo.py --all-frame-motion

# Run automated tests
python -m unittest -v
```

ROI editor controls: left-click to add points, `n` to finish a polygon (at least 3 points), `u` to undo the last point, `s` to save, and `q` to quit. ROIs are stored in `data/rois.json` with the camera ID and original frame dimensions. The demo scales ROI coordinates when it resizes the video. Saved ROI camera IDs must match the demo camera ID.

## Shared interface for SP2, SP7 and other teams

```python
from video_reader import read_frames

for frame in read_frames("data/vtest.avi", camera_id="cam01", size=(640, 480), target_fps=10):
    image = frame.image                 # NumPy BGR image: H x W x 3
    frame_id = frame.frame_id           # sequential ID in emitted stream
    timestamp = frame.timestamp         # seconds from source start
    camera_id = frame.camera_id
    source_frame_id = frame.source_frame_id  # original source frame index
    source_fps = frame.source_fps
```

`Frame` fields: `image`, `frame_id`, `timestamp`, `camera_id`, `has_motion`, `source_frame_id`, and `source_fps`. The four required collective fields are present and retain their specified meaning. `frame_id` is sequential after sampling; `source_frame_id` preserves the original index. Timestamps are based on the source FPS, not the sampled FPS. Images are BGR as expected by OpenCV. The reader releases its capture when exhausted or when iteration is stopped.

## ROI and motion behavior

ROIs are polygons in the coordinate system stored in the JSON file. `roi_mask()` creates a mask; `MotionDetector(regions=...)` calculates average flow only inside the union of those polygons. An empty ROI list means the full frame. `has_motion` is a general movement indicator, not person detection or an intrusion decision. SP2/SP7 should use the `Frame` image and metadata as input; they should not infer object identity from `has_motion`.

## Files

- `frame.py`: shared frame dataclass.
- `video_reader.py`: file/webcam/stream input, resizing and FPS sampling.
- `roi_manager.py`: ROI editing, validation, JSON persistence, scaling and masks.
- `optical_flow.py`: Farneback dense flow and visualization helpers.
- `lk_flow.py`: optional Lucas–Kanade sparse-flow experiment.
- `motion.py`: ROI-aware motion state estimator.
- `demo.py`: end-to-end demonstration.
- `test_sp01.py`: automated tests.

## Limitations and integration notes

- Camera/stream availability depends on the operating system, OpenCV backend, permissions and network.
- FPS metadata can be missing or inaccurate for some streams; a 25 FPS fallback is used when unavailable. Sampling is approximate and cannot create frames that the source did not provide.
- Optical flow measures apparent pixel movement, including camera shake, shadows and lighting changes; it does not identify people or vehicles.
- Motion thresholds (`t_on`, `t_off`) and flow resolution should be calibrated for each camera and scene. They are not universal performance claims.
- ROI coordinates are tied to the saved source frame dimensions and camera ID. Recreate ROIs if the camera view changes.
- Use only authorized footage and approved streams. Do not commit private footage, personal data, credentials or large model files.

## Suggested downstream contract

SP2/SP7 receive one `Frame` at a time from `read_frames()`. Bounding-box coordinates should refer to the dimensions of `frame.image`; timestamps should use `frame.timestamp`; and camera identity should use `frame.camera_id`. Agree with SP15 on serialization and API field names before integration.
