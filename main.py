import cv2
import time
from collections import Counter, defaultdict
from ultralytics import YOLO


# 1. Load YOLO model
print("Loading VisionTrack model...")
model = YOLO("yolo11n.pt")

# 2. Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam unavailable.")
    cap.release()
    raise SystemExit

# 3. Tracking statistics
tracked_objects = set()
class_totals = defaultdict(set)

# 4. FPS calculation
previous_time = time.perf_counter()
fps = 0.0

print("\nVisionTrack Analytics Started")
print("Press Q to exit.")

# 5. Main webcam processing loop
try:

    while True:

        success, frame = cap.read()

        if not success:
            print("Unable to read frame.")
            break

        # Object detection and tracking
        results = model.track(
            source=frame,
            persist=True,
            conf=0.40,
            imgsz=416,
            tracker="bytetrack.yaml",
            verbose=False,
            device="cpu"
        )

        result = results[0]

        # Draw detection boxes and tracking information
        annotated_frame = result.plot()

        # Frame analytics
        current_counts = Counter()
        confidences = []
        active_tracks = 0

        if result.boxes is not None and len(result.boxes) > 0:

            classes = result.boxes.cls.cpu().numpy().astype(int)
            scores = result.boxes.conf.cpu().numpy()

            # Count detected objects
            for class_id, score in zip(classes, scores):

                class_name = result.names[int(class_id)]

                current_counts[class_name] += 1
                confidences.append(float(score))

            # Tracking ID statistics
            if result.boxes.id is not None:

                ids = result.boxes.id.cpu().numpy().astype(int)

                active_tracks = len(ids)

                for class_id, object_id in zip(classes, ids):

                    class_name = result.names[int(class_id)]

                    tracked_objects.add((class_name, object_id))
                    class_totals[class_name].add(object_id)

        # Calculate FPS
        current_time = time.perf_counter()
        elapsed = current_time - previous_time

        if elapsed > 0:

            instant_fps = 1 / elapsed

            if fps == 0:
                fps = instant_fps
            else:
                fps = 0.9 * fps + 0.1 * instant_fps

        previous_time = current_time

        # Average confidence
        avg_confidence = (
            sum(confidences) / len(confidences)
            if confidences else 0
        )

        # Dashboard position
        panel_x = 10
        panel_y = 35

        # Display FPS
        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (panel_x, panel_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display total objects
        cv2.putText(
            annotated_frame,
            f"Objects: {sum(current_counts.values())}",
            (panel_x, panel_y + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2
        )

        # Display confidence
        cv2.putText(
            annotated_frame,
            f"Confidence: {avg_confidence:.2f}",
            (panel_x, panel_y + 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2
        )

        # Display active tracks
        cv2.putText(
            annotated_frame,
            f"Active tracks: {active_tracks}",
            (panel_x, panel_y + 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        # Display class-wise counts
        y_position = panel_y + 125

        for class_name, count in current_counts.items():

            cv2.putText(
                annotated_frame,
                f"{class_name}: {count}",
                (panel_x, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            y_position += 25

        # Show webcam output
        cv2.imshow(
            "VisionTrack - Analytics Dashboard",
            annotated_frame
        )

        # Exit condition - INSIDE while loop
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    # Always release webcam resources
    cap.release()
    cv2.destroyAllWindows()

    print("\nVisionTrack stopped successfully.")


# 6. Final session report
print("\nVISIONTRACK SESSION REPORT")
print("--------------------------")

print("Unique tracking IDs:", len(tracked_objects))

for class_name, ids in class_totals.items():

    print(
        f"{class_name}: {len(ids)} tracked IDs"
    )