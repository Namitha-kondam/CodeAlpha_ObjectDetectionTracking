"""
Real-time Object Detection and Tracking
----------------------------------------
Uses a pre-trained YOLOv8 model (Ultralytics) for detection and the
built-in ByteTrack (or BoT-SORT) tracker for assigning consistent IDs
to objects across frames.

Usage:
    python detect_track.py --source 0                     # webcam
    python detect_track.py --source path/to/video.mp4      # video file
    python detect_track.py --source 0 --tracker botsort.yaml
    python detect_track.py --source 0 --model yolov8s.pt --conf 0.5
"""

import argparse
import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time Object Detection and Tracking")
    parser.add_argument(
        "--source", type=str, default="0",
        help="Video source: '0' for default webcam, or a path/URL to a video file"
    )
    parser.add_argument(
        "--model", type=str, default="yolov8n.pt",
        help="Path or name of the YOLO model (auto-downloads if not present, e.g. yolov8n.pt, yolov8s.pt)"
    )
    parser.add_argument(
        "--tracker", type=str, default="bytetrack.yaml",
        help="Tracker config: 'bytetrack.yaml' or 'botsort.yaml'"
    )
    parser.add_argument(
        "--conf", type=float, default=0.4,
        help="Confidence threshold for detections (0-1)"
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save the annotated output video to output.mp4"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Convert "0" -> int(0) for webcam, otherwise keep as string path
    source = 0 if args.source == "0" else args.source

    print(f"[INFO] Loading model: {args.model}")
    model = YOLO(args.model)

    print(f"[INFO] Starting detection + tracking on source: {source}")
    print("[INFO] Press 'q' to quit the display window.")

    writer = None

    # model.track() with stream=True returns a generator of Results objects,
    # one per frame, each already containing tracked object IDs.
    results_generator = model.track(
        source=source,
        tracker=args.tracker,
        conf=args.conf,
        stream=True,
        persist=True,
        verbose=False
    )

    for result in results_generator:
        frame = result.plot()  # frame with boxes, labels, and track IDs drawn

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter("output.mp4", fourcc, 20.0, (w, h))
            writer.write(frame)

        cv2.imshow("Object Detection & Tracking (press 'q' to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if writer is not None:
        writer.release()
        print("[INFO] Saved annotated video to output.mp4")

    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
