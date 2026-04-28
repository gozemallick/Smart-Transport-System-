# Smart Transport System - Ambulance Detection and Distance Estimation

This project detects ambulances in traffic video using a custom YOLOv8n model, tracks the detected ambulance across frames with SORT, estimates its distance from the camera, and saves an annotated output video.

![Sample ambulance detection output](assets/sample_output_frame.jpg)

## Project Overview

The goal of this project is to support smart traffic management by detecting emergency vehicles in video. When an ambulance appears in a frame, the system marks it with a bounding box, assigns a tracking ID, estimates distance, and writes the processed result to an output video.

## Repository Structure

| File | Description |
| --- | --- |
| `bikeme.ipynb` | Training notebook for the custom YOLOv8n ambulance detector. |
| `game.py` | Main inference pipeline for detection, tracking, distance estimation, CSV logging, and video output. |
| `sort.py` | SORT tracker implementation using Kalman Filter and IOU matching. |
| `requirements.txt` | Python dependencies required to run the project. |
| `output_video30.avi` | Sample output video from the project. |
| `assets/sample_output_frame.jpg` | Sample frame extracted from the output video for README preview. |

## Data Pipeline

```text
Input traffic video
        |
        v
Read frame with OpenCV
        |
        v
YOLOv8n ambulance detection
        |
        v
Filter only ambulance detections by confidence
        |
        v
SORT object tracking across frames
        |
        v
Draw bounding box, tracking ID, and distance
        |
        v
Save output video and optional CSV log
```

## How It Works

1. Training

   `bikeme.ipynb` trains YOLOv8n on a custom ambulance dataset. The dataset is configured through a YOLO `data.yaml` file. After training, the best model weights are saved as `best.pt`.

   ```python
   from ultralytics import YOLO

   model = YOLO("yolov8n.yaml")
   results = model.train(
       data="/path/to/Ambulance.v20-final_dataset.yolov8/data.yaml",
       epochs=120
   )
   ```

2. Video input

   `game.py` receives an input video path and reads it frame by frame using OpenCV.

3. YOLOv8n detection

   Each frame is sent to the trained YOLOv8n model. The script keeps only detections where the class name is `ambulance` and the confidence score is greater than the selected threshold.

4. SORT tracking

   The detections are passed to SORT in this format:

   ```text
   [x1, y1, x2, y2, confidence]
   ```

   SORT uses a Kalman Filter to predict object movement and IOU matching to connect detections between frames. This gives the same ambulance a stable tracking ID across multiple frames.

5. Distance estimation

   Distance is estimated from the ambulance bounding-box height:

   ```python
   distance = (known_height * focal_length) / bbox_height
   ```

   A larger bounding box means the ambulance is closer. A smaller bounding box means it is farther away.

6. Output

   The script writes an annotated video and can also save a CSV file containing frame number, tracking ID, confidence, bounding-box coordinates, and estimated distance.

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the detector:

```bash
python game.py --model path/to/best.pt --input path/to/input_video.mp4 --output output_video.avi
```

Run with CSV logging:

```bash
python game.py --model path/to/best.pt --input path/to/input_video.mp4 --output output_video.avi --csv ambulance_tracking.csv
```

Run with live preview:

```bash
python game.py --model path/to/best.pt --input path/to/input_video.mp4 --output output_video.avi --show
```

Optional arguments:

| Argument | Description | Default |
| --- | --- | --- |
| `--confidence` | Minimum confidence required for ambulance detection. | `0.25` |
| `--known-height` | Approximate real ambulance height in meters. | `2.5` |
| `--focal-length` | Camera focal length calibration value. | `700` |
| `--csv` | Path to save tracking and distance results. | Disabled |
| `--show` | Show live preview window while processing. | Disabled |

## CSV Output

When `--csv` is used, the project saves:

```text
frame, track_id, confidence, x1, y1, x2, y2, distance_m
```

This is useful for later analysis, plotting, or comparing ambulance movement over time.

## Should the Training Notebook Be Uploaded?

Yes. Upload `bikeme.ipynb` because it explains how the custom YOLOv8n model was trained. Before uploading, clear very large notebook outputs and avoid including private dataset credentials or unnecessary local paths.

## Recommended GitHub Improvements

- Add `bikeme.ipynb` to show the training process.
- Add a short dataset section with dataset source, classes, and image count if the dataset can be shared.
- Upload large model weights such as `best.pt` through GitHub Releases or cloud storage instead of committing them directly.
- Add more output screenshots or a short demo GIF.
- Add a license if you want others to reuse the project.
- Add a project report or architecture diagram for academic submission.
- Calibrate `known_height` and `focal_length` with real camera measurements for better distance accuracy.

## Note

The current distance calculation is an approximation. For real deployment, camera calibration and real-world validation are required.
