# VisionTrack – Real-Time Object Detection and Tracking

VisionTrack is a computer vision project built using Python, OpenCV and YOLO11. It detects objects in images and videos, tracks detected objects across video frames, and generates analytical reports through an interactive Streamlit dashboard.

## Project Objectives

- Detect multiple objects using a pretrained YOLO model.
- Perform real-time webcam object detection.
- Track objects across video frames using ByteTrack.
- Analyse detection confidence and object frequency.
- Generate downloadable CSV and JSON reports.
- Benchmark model inference performance on CPU.

## Technologies Used

1. Python (Core programming)
2. YOLO11n (Object detection)
3. Ultralytics (Model implementation)
4. OpenCV (Image and video processing)
5. ByteTrack (Object tracking)
6. Streamlit (Interactive dashboard)
7. Pandas (Analytics and reports)
8. NumPy (Numerical operations)

## Project Architecture

```text
VisionTrack/
│
├── src/
│   ├── __init__.py
│   ├── detector.py
│   ├── video_processor.py
│   └── benchmark.py
│
├── input/
├── output/
├── main.py
├── app.py
├── environment_check.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Features

### 1. Image Detection
- Upload an image.
- Detect multiple objects.
- Display bounding boxes and confidence scores.
- Download the annotated image.

### 2. Real-Time Webcam Detection
- Live webcam object detection.
- Bounding-box visualisation.
- Detection confidence display.

### 3. Video Object Tracking
- Process uploaded videos.
- Track objects across frames.
- Assign tracking IDs using ByteTrack.
- Generate processed video output.

### 4. Advanced Analytics
- Total detections.
- Average confidence.
- Object frequency.
- Unique tracking ID estimates.
- Frame-wise detection records.
- CSV and JSON report exports.

### 5. Model Benchmarking

Benchmark configuration:
- Model: YOLO11n
- Device: CPU
- Iterations: 30

Results:

Average inference time- 81.75 ms
Estimated inference FPS- 12.23
Iterations- 30 

Note: These results represent inference on a synthetic 416 × 416 image. They are not equivalent to full webcam or video-processing FPS.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd VisionTrack
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running VisionTrack

### Streamlit Dashboard

```bash
streamlit run app.py
```

### Webcam Detection

```bash
python main.py
```

### CPU Benchmark

```bash
python -m src.benchmark
```

## Limitations

- CPU inference is slower than GPU inference.
- Detection accuracy depends on lighting, image quality and object visibility.
- Tracking IDs may change during tracking.
- Long videos may require substantial processing time and memory.
- Benchmark results depend on hardware and execution conditions.

## Future Improvements

- Object counting across defined regions.
- Detection history and session analytics.
- Improved tracking consistency.
- Custom object detection model training.
- Performance optimisation.
- Real-time dashboard updates.

## Project Status

Core implementation completed:
- Image detection
- Webcam detection
- Video processing
- Object tracking
- Analytics and report generation
- CPU benchmarking

## Author

Shambhavi Singh
Computer Science and Engineering Student

---

**VisionTrack – Seeing, Detecting, Understanding.**