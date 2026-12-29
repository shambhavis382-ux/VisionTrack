import numpy as np
from src.detector import VisionTrackDetector


def test_detector_initialization():
    detector = VisionTrackDetector()

    assert detector.model is not None


def test_detector_output_format():
    detector = VisionTrackDetector()

    image = np.zeros((416, 416, 3), dtype=np.uint8)

    annotated_image, detections = detector.detect(
        image,
        confidence=0.40
    )

    assert annotated_image is not None
    assert annotated_image.shape == image.shape
    assert isinstance(detections, list)

    for detection in detections:
        assert "object" in detection
        assert "confidence" in detection
        assert isinstance(detection["object"], str)
        assert isinstance(detection["confidence"], float)