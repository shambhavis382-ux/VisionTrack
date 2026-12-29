import cv2
import torch
import numpy as np
import ultralytics

print("=" * 45)
print("       VISIONTRACK SYSTEM CHECK")
print("=" * 45)

print("OpenCV:", cv2.__version__)
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("Ultralytics:", ultralytics.__version__)

print("CUDA available:", torch.cuda.is_available())

print("\nVisionTrack environment is ready!")
