# CodeAlpha_ObjectDetectionTracking

Real-time object detection and multi-object tracking using **YOLOv8** (Ultralytics) and **OpenCV**.

## Features
- Real-time video input from a webcam or a video file
- Detection using pre-trained **YOLOv8** (drop-in replaceable with YOLOv5/Faster R-CNN if preferred)
- Bounding boxes + class labels drawn on every frame
- Object tracking with consistent IDs using **ByteTrack** (default) or **BoT-SORT**
- Optional saving of the annotated output video

## Why ByteTrack instead of separate SORT/Deep SORT code?
The task calls for tracking algorithms like SORT or Deep SORT. Ultralytics' YOLOv8 ships with **ByteTrack** and **BoT-SORT** built directly into the `.track()` API — these are newer, more accurate evolutions of the same idea (associating detections across frames using motion + appearance cues) and require zero extra glue code. This keeps the project simple while still meeting the "detect + assign tracking IDs across frames" requirement. If you specifically need classic SORT/DeepSORT for the submission, the `deep-sort-realtime` PyPI package can be swapped in — happy to provide that version too if needed.

## Tech Stack
- Python
- OpenCV (video capture & display)
- Ultralytics YOLOv8 (detection)
- ByteTrack / BoT-SORT (tracking, bundled with Ultralytics)

## Project Structure
```
CodeAlpha_ObjectDetectionTracking/
├── detect_track.py
└── requirements.txt
```

## Setup & Run

1. Clone the repo:
   ```bash
   git clone https://github.com/<your-username>/CodeAlpha_ObjectDetectionTracking.git
   cd CodeAlpha_ObjectDetectionTracking
   ```

2. (Recommended) Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run on your webcam:
   ```bash
   python detect_track.py --source 0
   ```

   Or run on a video file:
   ```bash
   python detect_track.py --source path/to/video.mp4
   ```

   Save the annotated output:
   ```bash
   python detect_track.py --source 0 --save
   ```

   Use a larger, more accurate model:
   ```bash
   python detect_track.py --source 0 --model yolov8s.pt
   ```

   Press **q** to quit the display window.

## Notes
- The first run automatically downloads the YOLOv8 weights file (`yolov8n.pt` by default, ~6MB) — an internet connection is required for this one-time download.
- `yolov8n.pt` (nano) is fastest and best for CPU/webcam demos. Use `yolov8s.pt`/`yolov8m.pt` for higher accuracy if you have a GPU.
- Detected classes come from the COCO dataset (80 common object classes: person, car, dog, etc.).

## Author
Built as part of the CodeAlpha Internship Program.
