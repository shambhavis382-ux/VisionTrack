import time
import csv
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def benchmark_model(
    model_path="yolo11n.pt",
    image_sizes=(320, 416, 640),
    warmup_iterations=5,
    benchmark_iterations=30
):
    print("Loading YOLO11n model...")
    model = YOLO(model_path)

    results = []

    for image_size in image_sizes:

        print(f"\nTesting image size: {image_size}x{image_size}")

        # Create a synthetic test image
        image = np.zeros(
            (image_size, image_size, 3),
            dtype=np.uint8
        )

        # Warm-up phase
        print("Warming up model...")

        for _ in range(warmup_iterations):
            model.predict(
                source=image,
                imgsz=image_size,
                device="cpu",
                verbose=False
            )

        # Actual benchmark
        inference_times = []

        print("Running benchmark...")

        for iteration in range(benchmark_iterations):

            start_time = time.perf_counter()

            model.predict(
                source=image,
                imgsz=image_size,
                device="cpu",
                verbose=False
            )

            end_time = time.perf_counter()

            elapsed = end_time - start_time
            inference_times.append(elapsed * 1000)

            print(
                f"Iteration {iteration + 1}/"
                f"{benchmark_iterations} completed"
            )

        # Calculate statistics
        average_time = sum(inference_times) / len(inference_times)
        minimum_time = min(inference_times)
        maximum_time = max(inference_times)
        estimated_fps = 1000 / average_time

        results.append({
            "image_size": image_size,
            "iterations": benchmark_iterations,
            "average_ms": round(average_time, 2),
            "minimum_ms": round(minimum_time, 2),
            "maximum_ms": round(maximum_time, 2),
            "estimated_fps": round(estimated_fps, 2)
        })

    # Display results
    print("\nVISIONTRACK ADVANCED BENCHMARK")
    print("--------------------------------")

    for result in results:
        print(f"\nResolution: {result['image_size']}x"
              f"{result['image_size']}")
        print(f"Average inference: {result['average_ms']} ms")
        print(f"Minimum inference: {result['minimum_ms']} ms")
        print(f"Maximum inference: {result['maximum_ms']} ms")
        print(f"Estimated FPS: {result['estimated_fps']}")

    # Export results to CSV
    output_directory = Path("docs")
    output_directory.mkdir(exist_ok=True)

    csv_path = output_directory / "benchmark_comparison.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nBenchmark completed successfully.")
    print(f"Results saved to: {csv_path}")


if __name__ == "__main__":
    benchmark_model()