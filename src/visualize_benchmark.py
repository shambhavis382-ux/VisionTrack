import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load benchmark results
csv_path = Path("docs/benchmark_comparison.csv")

if not csv_path.exists():
    raise FileNotFoundError(
        "Benchmark CSV not found. Run src.benchmark first."
    )

data = pd.read_csv(csv_path)

# Create graph output directory
output_dir = Path("docs/graphs")
output_dir.mkdir(parents=True, exist_ok=True)

# Graph 1: Average inference time
plt.figure(figsize=(9, 5))
plt.plot(
    data["image_size"],
    data["average_ms"],
    marker="o"
)
plt.title("VisionTrack - Average Inference Time")
plt.xlabel("Image Resolution (pixels)")
plt.ylabel("Inference Time (ms)")
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "inference_time.png", dpi=300)
plt.show()

# Graph 2: Estimated FPS
plt.figure(figsize=(9, 5))
plt.plot(
    data["image_size"],
    data["estimated_fps"],
    marker="o"
)
plt.title("VisionTrack - Estimated Inference FPS")
plt.xlabel("Image Resolution (pixels)")
plt.ylabel("Estimated FPS")
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "inference_fps.png", dpi=300)
plt.show()

# Graph 3: Minimum and maximum inference time
plt.figure(figsize=(9, 5))
plt.plot(
    data["image_size"],
    data["minimum_ms"],
    marker="o",
    label="Minimum"
)
plt.plot(
    data["image_size"],
    data["maximum_ms"],
    marker="o",
    label="Maximum"
)
plt.title("VisionTrack - Inference Time Range")
plt.xlabel("Image Resolution (pixels)")
plt.ylabel("Inference Time (ms)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "inference_range.png", dpi=300)
plt.show()

print("\nBenchmark graphs generated successfully!")
print(f"Saved in: {output_dir}")