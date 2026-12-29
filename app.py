import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from pathlib import Path
from PIL import Image

from src.detector import VisionTrackDetector
from src.video_processor import process_video


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="VisionTrack | Computer Vision",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. LOAD DETECTION MODEL
# ==========================================

@st.cache_resource
def load_detector():
    return VisionTrackDetector()


try:
    detector = load_detector()

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ==========================================
# 3. SIDEBAR SETTINGS
# ==========================================

st.sidebar.title("VISIONTRACK")

st.sidebar.caption(
    "Computer Vision & Object Detection Platform"
)

st.sidebar.divider()

st.sidebar.subheader("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.40,
    step=0.05
)

st.sidebar.info(
    "Model: YOLO11n\n\n"
    "Tracking: ByteTrack\n\n"
    "Processing: CPU"
)

st.sidebar.divider()

st.sidebar.caption("VisionTrack | Development Version 1.0")


# ==========================================
# 4. MAIN DASHBOARD
# ==========================================

st.title("VISIONTRACK")

st.subheader(
    "Real-Time Object Detection & Tracking Platform"
)

st.write(
    "An intelligent Computer Vision application "
    "for detecting, tracking and analysing objects "
    "in images and videos."
)

st.divider()


# ==========================================
# 5. IMAGE DETECTION
# ==========================================

st.header("01 | Image Detection")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"],
    key="image_upload"
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    image_array = np.array(image)

    col1, col2 = st.columns(2)

    with st.spinner("Analysing image..."):

        annotated_image, detections = detector.detect(
            image_array,
            confidence
        )

    annotated_rgb = cv2.cvtColor(
        annotated_image,
        cv2.COLOR_BGR2RGB
    )

    with col1:

        st.subheader("Original Image")

        st.image(
            image_array,
            use_container_width=True
        )

    with col2:

        st.subheader("Detection Result")

        st.image(
            annotated_rgb,
            use_container_width=True
        )

    st.divider()

    st.subheader("Image Detection Analytics")

    total_objects = len(detections)

    average_confidence = (
        sum(item["confidence"] for item in detections)
        / total_objects
        if total_objects else 0
    )

    metric1, metric2 = st.columns(2)

    metric1.metric(
        "Objects Detected",
        total_objects
    )

    metric2.metric(
        "Average Confidence",
        f"{average_confidence:.2%}"
    )

    if detections:

        image_df = pd.DataFrame(detections)

        st.subheader("Detection Details")

        st.dataframe(
            image_df,
            use_container_width=True
        )

        st.subheader("Object Distribution")

        image_frequency = (
            image_df["object"]
            .value_counts()
            .rename_axis("Object")
            .to_frame("Count")
        )

        st.bar_chart(image_frequency)

    else:

        st.warning("No objects detected in this image.")

    # Download annotated image

    success, encoded_image = cv2.imencode(
        ".jpg",
        annotated_image
    )

    if success:

        st.download_button(
            label="Download Annotated Image",
            data=encoded_image.tobytes(),
            file_name="visiontrack_result.jpg",
            mime="image/jpeg"
        )


# ==========================================
# 6. VIDEO DETECTION AND TRACKING
# ==========================================

st.divider()

st.header("02 | Video Detection & Tracking")

uploaded_video = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov"],
    key="video_upload"
)


if uploaded_video is not None:

    st.subheader("Original Video")

    st.video(uploaded_video)

    if st.button(
        "Start Video Detection",
        type="primary"
    ):

        input_path = None
        output_path = None

        try:

            # Create temporary input file

            video_extension = (
                Path(uploaded_video.name).suffix or ".mp4"
            )

            with tempfile.NamedTemporaryFile(
                suffix=video_extension,
                delete=False
            ) as temp_input:

                temp_input.write(
                    uploaded_video.getvalue()
                )

                input_path = temp_input.name

            # Create temporary output file

            with tempfile.NamedTemporaryFile(
                suffix=".mp4",
                delete=False
            ) as temp_output:

                output_path = temp_output.name

            st.info(
                "Video processing started. "
                "Please wait..."
            )

            progress_bar = st.progress(0)

            status_text = st.empty()

            status_text.write(
                "Analysing video frames..."
            )

            # Process video

            report = process_video(
                input_path=input_path,
                output_path=output_path,
                detector=detector,
                confidence=confidence,
                progress_callback=progress_bar.progress
            )

            progress_bar.progress(1.0)

            status_text.success(
                "Video processing completed!"
            )

            # Read processed video

            with open(output_path, "rb") as video_file:

                video_bytes = video_file.read()

            # ==================================
            # PROCESSED VIDEO
            # ==================================

            st.subheader("Processed Video")

            st.video(video_bytes)

            st.download_button(
                label="Download Processed Video",
                data=video_bytes,
                file_name="visiontrack_processed.mp4",
                mime="video/mp4"
            )

            st.divider()

            # ==================================
            # VIDEO STATISTICS
            # ==================================

            st.subheader("Video Analytics")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Frames Processed",
                report["processed_frames"]
            )

            col2.metric(
                "Total Detections",
                report["total_detections"]
            )

            col3.metric(
                "Average Confidence",
                f'{report["average_confidence"]:.1%}'
            )

            col4.metric(
                "Unique Tracking IDs",
                report["unique_tracks"]
            )

            # ==================================
            # CLASS-WISE DETECTION FREQUENCY
            # ==================================

            st.divider()

            st.subheader(
                "Object Detection Frequency"
            )

            if report["class_counts"]:

                class_data = pd.DataFrame(
                    list(
                        report["class_counts"].items()
                    ),
                    columns=[
                        "Object",
                        "Detections"
                    ]
                ).set_index("Object")

                st.bar_chart(class_data)

                st.dataframe(
                    class_data,
                    use_container_width=True
                )

            else:

                st.warning(
                    "No objects detected in this video."
                )

            # ==================================
            # UNIQUE TRACKING STATISTICS
            # ==================================

            st.divider()

            st.subheader(
                "Unique Tracks by Object Class"
            )

            if report["class_tracks"]:

                track_data = pd.DataFrame(
                    list(
                        report["class_tracks"].items()
                    ),
                    columns=[
                        "Object",
                        "Unique Tracks"
                    ]
                ).set_index("Object")

                st.bar_chart(track_data)

                st.dataframe(
                    track_data,
                    use_container_width=True
                )

            else:

                st.info(
                    "No tracking IDs were assigned."
                )

            # ==================================
            # ADVANCED DETECTION ANALYTICS
            # ==================================

            st.divider()

            st.header(
                "03 | Advanced Detection Analytics"
            )

            records = report["detection_records"]

            if records:

                detection_df = pd.DataFrame(records)

                st.subheader(
                    "Frame-by-Frame Detection Records"
                )

                st.dataframe(
                    detection_df,
                    use_container_width=True
                )

                # Object frequency

                st.subheader(
                    "Object Frequency Analysis"
                )

                frequency = (
                    detection_df["object"]
                    .value_counts()
                    .rename_axis("Object")
                    .to_frame("Detection Count")
                )

                st.bar_chart(frequency)

                # Confidence distribution

                st.subheader(
                    "Confidence Distribution"
                )

                st.line_chart(
                    detection_df["confidence"]
                )

                # ==================================
                # CSV EXPORT
                # ==================================

                st.divider()

                st.subheader(
                    "Export Detection Reports"
                )

                csv_data = detection_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download CSV Report",
                    data=csv_data,
                    file_name=(
                        "visiontrack_detection_records.csv"
                    ),
                    mime="text/csv"
                )

                # ==================================
                # JSON EXPORT
                # ==================================

                json_data = detection_df.to_json(
                    orient="records",
                    indent=4
                )

                st.download_button(
                    label="Download JSON Report",
                    data=json_data,
                    file_name=(
                        "visiontrack_detection_records.json"
                    ),
                    mime="application/json"
                )

            else:

                st.warning(
                    "No detection records available."
                )

        except Exception as error:

            st.error(
                f"Video processing failed: {error}"
            )

        finally:

            # Clean up temporary files

            if input_path and os.path.exists(input_path):

                os.remove(input_path)

            if output_path and os.path.exists(output_path):

                os.remove(output_path)


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "VISIONTRACK | Computer Vision & Object Detection "
    "| Built with Python, OpenCV, YOLO and Streamlit"
)