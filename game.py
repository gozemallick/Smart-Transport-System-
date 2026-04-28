import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from sort import Sort


KNOWN_HEIGHT = 2.5
FOCAL_LENGTH = 700


def calculate_distance(bbox_height, known_height=KNOWN_HEIGHT, focal_length=FOCAL_LENGTH):
    """Estimate distance from camera using object height in the frame."""
    if bbox_height <= 0:
        return 0.0
    return (known_height * focal_length) / bbox_height


def calculate_iou(box_a, box_b):
    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    intersection_width = max(0, x_right - x_left)
    intersection_height = max(0, y_bottom - y_top)
    intersection_area = intersection_width * intersection_height

    box_a_area = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    box_b_area = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union_area = box_a_area + box_b_area - intersection_area

    if union_area == 0:
        return 0.0
    return intersection_area / union_area


def find_matching_confidence(tracked_box, detections):
    best_score = 0.0
    best_iou = 0.0
    for detection in detections:
        detection_box = detection[:4]
        iou = calculate_iou(tracked_box, detection_box)
        if iou > best_iou:
            best_iou = iou
            best_score = detection[4]
    return best_score


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Detect ambulances in a video, track them with SORT, and estimate distance."
    )
    parser.add_argument("--model", required=True, help="Path to trained YOLO weights, for example best.pt")
    parser.add_argument("--input", required=True, help="Path to input traffic video")
    parser.add_argument("--output", default="output_video.avi", help="Path to save annotated output video")
    parser.add_argument("--csv", default=None, help="Optional path to save tracking and distance data as CSV")
    parser.add_argument("--confidence", type=float, default=0.25, help="Minimum confidence for ambulance detection")
    parser.add_argument("--known-height", type=float, default=KNOWN_HEIGHT, help="Approximate real ambulance height in meters")
    parser.add_argument("--focal-length", type=float, default=FOCAL_LENGTH, help="Camera focal length calibration value")
    parser.add_argument("--show", action="store_true", help="Show live preview window while processing")
    return parser


def process_video(
    model_path,
    input_path,
    output_path,
    confidence,
    known_height,
    focal_length,
    csv_path=None,
    show=False,
):
    model = YOLO(model_path)
    tracker = Sort()

    video = cv2.VideoCapture(input_path)
    writer = None
    csv_file = None
    csv_writer = None

    if not video.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_path}")

    frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video.get(cv2.CAP_PROP_FPS) or 30

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if csv_path:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "track_id", "confidence", "x1", "y1", "x2", "y2", "distance_m"])

    try:
        frame_number = 0
        while True:
            grabbed, frame = video.read()
            if not grabbed:
                break

            frame_number += 1
            results = model(frame, verbose=False)
            detections = []

            for result in results:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    score = float(box.conf[0])
                    class_name = model.names[class_id]

                    if class_name != "ambulance" or score < confidence:
                        continue

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections.append([x1, y1, x2, y2, score])

            dets = np.array(detections, dtype=float) if detections else np.empty((0, 5))
            tracked_objects = tracker.update(dets)

            ambulance_detected = len(tracked_objects) > 0
            for obj in tracked_objects:
                x1, y1, x2, y2 = map(int, obj[:4])
                track_id = int(obj[4])
                bbox_height = y2 - y1
                distance = calculate_distance(bbox_height, known_height, focal_length)
                matched_confidence = find_matching_confidence([x1, y1, x2, y2], detections)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"ID {track_id} | Ambulance | {distance:.2f} m",
                    (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                if csv_writer:
                    csv_writer.writerow(
                        [frame_number, track_id, round(matched_confidence, 4), x1, y1, x2, y2, round(distance, 2)]
                    )

            if ambulance_detected:
                cv2.putText(
                    frame,
                    "Ambulance Detected!",
                    (50, frame_height - 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )

            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height), True)

            writer.write(frame)

            if show:
                cv2.imshow("Ambulance Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if writer is not None:
            writer.release()
        video.release()
        if csv_file is not None:
            csv_file.close()
        if show:
            cv2.destroyAllWindows()

    print(f"Output video saved to: {output_path}")
    if csv_path:
        print(f"Tracking CSV saved to: {csv_path}")


def main():
    args = build_arg_parser().parse_args()
    process_video(
        model_path=args.model,
        input_path=args.input,
        output_path=args.output,
        confidence=args.confidence,
        known_height=args.known_height,
        focal_length=args.focal_length,
        csv_path=args.csv,
        show=args.show,
    )


if __name__ == "__main__":
    main()
