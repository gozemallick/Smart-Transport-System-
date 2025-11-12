import numpy as np
import cv2
from ultralytics import YOLO
from sort import Sort

tracker = Sort()
last_distances = {}

KNOWN_HEIGHT = 2.5 
FOCAL_LENGTH = 700 

def calculate_distance(bbox_height):
    """Estimate distance to the ambulance using bounding box height."""
    return (KNOWN_HEIGHT * FOCAL_LENGTH) / bbox_height

def process_video(input_path, output_path, confidence):

    model = YOLO(r"D:/smart_traffic_signal_control_system/weights/best.pt")

    vs = cv2.VideoCapture(input_path)
    writer = None

    if not vs.isOpened():
        print("Error: Could not open input video.")
        return

    frame_width = int(vs.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(vs.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(vs.get(cv2.CAP_PROP_FPS))

    while True:
        grabbed, frame = vs.read()
        if not grabbed:
            break

        results = model(frame)

        detections = []
        ambulance_detected = False
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                score = box.conf[0]
                x1, y1, x2, y2 = map(int, box.xyxy[0])  

                if model.names[class_id] == "ambulance" and score >= confidence:
                    ambulance_detected = True 

                    bbox_height = y2 - y1
                    distance = calculate_distance(bbox_height) 
                    detections.append([x1, y1, x2, y2, score, distance])

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"Ambulance: {distance:.2f} m", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if ambulance_detected:
            cv2.putText(frame, "Ambulance Detected!", (50, frame_height - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        dets = np.array([[det[0], det[1], det[2], det[3], det[4]] for det in detections])
        tracked_objects = tracker.update(dets)

        for obj in tracked_objects:
            obj_id = int(obj[4])
            x1, y1, x2, y2 = map(int, obj[:4])
            bbox_height = y2 - y1
            distance = calculate_distance(bbox_height)

        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height), True)

        writer.write(frame)

        cv2.imshow("Ambulance Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    writer.release()
    vs.release()
    cv2.destroyAllWindows()
    print("Output video saved successfully.")

input_path = r"D:/smart_traffic_signal_control_system/traffic videos/3495235755-preview.mp4"
output_path = r"D:/smart_traffic_signal_control_system/Ambulance.v20-final_dataset.yolov8/output/output_video39.avi"
confidence = 0.1
process_video(input_path, output_path, confidence)
