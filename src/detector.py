from ultralytics import YOLO
import cv2
import numpy as np


class VisionTrackDetector:

    def __init__(self, model_path="yolo11n.pt"):

        self.model = YOLO(model_path)

    def detect(self, image, confidence=0.40):

        if image is None:
            raise ValueError("Input image cannot be empty.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if image.size == 0:
            raise ValueError("Input image has no data.")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a three-channel image.")

        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")

        results = self.model.predict(
            source=image,
            conf=confidence,
            imgsz=416,
            device="cpu",
            verbose=False
        )

        result = results[0]
        annotated_image = result.plot()

        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0])
                score = float(box.conf[0])

                detections.append({
                    "object": result.names[class_id],
                    "confidence": round(score, 3)
                })

        return annotated_image, detections