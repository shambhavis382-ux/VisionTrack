# VisionTrack – Experimental Evaluation

## 1. Experimental Environment

| Parameter | Configuration |
|---|---|
| Operating System | Windows |
| Processing Device | CPU |
| Detection Model | YOLO11n |
| Framework | Ultralytics |
| Image Size | 416 × 416 |
| Benchmark Iterations | 30 |
| Tracking Algorithm | ByteTrack |

## 2. Baseline Benchmark Results

Average Inference Time- 81.75 ms 
Estimated Inference FPS- 12.23 
Iterations- 30 

## 3. Performance Interpretation

The baseline benchmark indicates an average inference time of 81.75 milliseconds.

The corresponding estimated inference throughput is approximately 12.23 predictions per second.

These results were obtained using a synthetic image and represent model inference performance rather than complete application throughput.

## 4. Further Experiments

The following experiments are proposed:

1. Test different input image sizes.
2. Compare model inference performance across repeated runs.
3. Measure uploaded-video processing time.
4. Evaluate detection confidence under different lighting conditions.
5. Observe tracking consistency across video sequences.

## 5. Evaluation Limitations

The initial benchmark does not measure detection accuracy against ground-truth annotations.

It also does not establish tracking accuracy or complete application FPS.

Further experiments are required to evaluate these characteristics.

## 6. Conclusion

The initial experiment establishes a CPU inference baseline for VisionTrack.

Future testing can provide a more comprehensive understanding of detection performance, tracking behaviour and processing efficiency.