# VisionTrack – Technical Architecture

## 1. System Overview

VisionTrack is a Python-based computer vision application designed to detect and track objects in images, webcam streams and uploaded videos.

The application uses YOLO11n for object detection, OpenCV for image and video processing, and ByteTrack for multi-object tracking.

A Streamlit dashboard provides an interface for image and video analysis.

## 2. System Modules

### 2.1 Input Module
Accepts image files, uploaded videos and webcam frames.

### 2.2 Detection Module
Uses YOLO11n to identify objects and generate bounding boxes, class labels and confidence scores.

### 2.3 Tracking Module
Uses ByteTrack to associate detections across consecutive video frames and assign tracking IDs.

### 2.4 Analytics Module
Calculates detection statistics, object frequency, average confidence and tracking information.

### 2.5 Visualisation Module
Displays annotated images, processed videos, charts and downloadable reports.

### 2.6 Benchmark Module
Measures average model inference time and estimates inference FPS.

## 3. Technologies

- Python
- YOLO11n
- Ultralytics
- OpenCV
- ByteTrack
- Streamlit
- NumPy
- Pandas

## 4. Detection Workflow

1. Receive an input image or video frame.
2. Pass the input to the YOLO11n model.
3. Generate object detections.
4. Extract class labels and confidence scores.
5. Draw bounding boxes around detected objects.
6. Display or save the annotated output.

## 5. Tracking Workflow

1. Read a video frame.
2. Detect objects using YOLO11n.
3. Pass detections to ByteTrack.
4. Associate detections with existing tracks.
5. Retrieve tracking IDs.
6. Store tracking information.
7. Repeat for subsequent frames.

## 6. Performance Evaluation

The initial CPU benchmark produced:

- Iterations: 30
- Average inference time: 81.75 ms
- Estimated inference FPS: 12.23

These measurements were obtained using a synthetic 416 × 416 image.

They represent model inference performance, not complete application throughput.

## 7. Limitations

- CPU processing limits throughput.
- Tracking IDs may change when tracking continuity is lost.
- Detection quality depends on image conditions.
- Long videos can increase processing time and memory consumption.

## 8. Conclusion

VisionTrack demonstrates an integrated object detection, tracking and analytics workflow using modern computer vision tools.

The modular architecture allows future improvements in tracking, performance and reporting.