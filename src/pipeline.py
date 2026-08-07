"""
Batch inference entry point.

Reads a video file, runs car detection and plate OCR independently per
sampled frame (decoupled — plate OCR is not scoped to car boxes), and
writes structured detection records to a local CSV.

S3 I/O is deliberately not wired in yet — this script is the unit to
validate before the Docker/S3/CI-CD layers go on top of it.
"""

import argparse
import csv
import sys
from datetime import datetime, timezone

import cv2

from detect import CarDetector
from ocr import PlateNotFoundError, PlateReader


def process_video(video_path: str, cascade_path: str, frame_skip: int, output_path: str) -> None:
    car_detector = CarDetector(cascade_path)
    plate_reader = PlateReader()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "frame_id", "plate_text", "confidence", "direction"])

        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % frame_skip == 0:
                cars = car_detector.detect(frame)

                if cars:
                    try:
                        plate_text, confidence = plate_reader.read(frame)
                    except PlateNotFoundError:
                        plate_text, confidence = None, None

                    writer.writerow([
                        datetime.now(timezone.utc).isoformat(),
                        frame_id,
                        plate_text,
                        confidence,
                        None,  # direction: not derivable without cross-frame tracking (deferred)
                    ])

            frame_id += 1

    cap.release()


def main():
    parser = argparse.ArgumentParser(description="Batch vehicle detection + plate OCR")
    parser.add_argument("video_path", help="Path to input video file")
    parser.add_argument("--cascade", default="models/cars.xml", help="Path to HAAR cascade XML")
    parser.add_argument("--frame-skip", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--output", default="detections.csv", help="Output CSV path")
    args = parser.parse_args()

    process_video(args.video_path, args.cascade, args.frame_skip, args.output)


if __name__ == "__main__":
    sys.exit(main())
