import cv2
from collections import Counter, defaultdict


def process_video(
    input_path,
    output_path,
    detector,
    confidence=0.40,
    progress_callback=None
):

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise ValueError("Could not open input video.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    original_fps = cap.get(cv2.CAP_PROP_FPS)

    if original_fps <= 0:
        original_fps = 25.0

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        original_fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise ValueError("Could not create output video.")

    total_detections = 0
    total_confidence = 0.0
    processed_frames = 0

    class_counts = Counter()
    unique_tracks = defaultdict(set)

    detection_records = []

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            results = detector.model.track(
                source=frame,
                persist=True,
                conf=confidence,
                imgsz=416,
                tracker="bytetrack.yaml",
                device="cpu",
                verbose=False
            )

            result = results[0]
            annotated_frame = result.plot()

            active_tracks = 0

            if result.boxes is not None and len(result.boxes) > 0:

                classes = result.boxes.cls.cpu().numpy().astype(int)
                scores = result.boxes.conf.cpu().numpy()

                ids = None

                if result.boxes.id is not None:
                    ids = result.boxes.id.cpu().numpy().astype(int)
                    active_tracks = len(ids)

                for index, (class_id, score) in enumerate(
                    zip(classes, scores)
                ):

                    class_name = result.names[int(class_id)]

                    track_id = (
                        int(ids[index]) if ids is not None else None
                    )

                    class_counts[class_name] += 1
                    total_detections += 1
                    total_confidence += float(score)

                    if track_id is not None:
                        unique_tracks[class_name].add(track_id)

                    detection_records.append({
                        "frame": processed_frames + 1,
                        "object": class_name,
                        "confidence": round(float(score), 4),
                        "tracking_id": track_id
                    })

            cv2.putText(
                annotated_frame,
                f"Active tracks: {active_tracks}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            writer.write(annotated_frame)

            processed_frames += 1

            if progress_callback and total_frames > 0:

                progress_callback(
                    min(processed_frames / total_frames, 1.0)
                )

    finally:

        cap.release()
        writer.release()

    average_confidence = (
        total_confidence / total_detections
        if total_detections else 0
    )

    total_unique_tracks = sum(
        len(ids) for ids in unique_tracks.values()
    )

    return {
        "processed_frames": processed_frames,
        "total_detections": total_detections,
        "average_confidence": round(average_confidence, 3),
        "class_counts": dict(class_counts),
        "unique_tracks": total_unique_tracks,
        "class_tracks": {
            name: len(ids)
            for name, ids in unique_tracks.items()
        },
        "detection_records": detection_records,
        "output_path": output_path
    }