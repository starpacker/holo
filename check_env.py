import sys
import os

result = []
result.append(f"Python: {sys.version}")

try:
    import torch
    result.append(f"PyTorch: {torch.__version__}")
    result.append(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        result.append(f"CUDA devices: {torch.cuda.device_count()}")
        result.append(f"Device name: {torch.cuda.get_device_name(0)}")
    else:
        result.append("No CUDA device")
except ImportError:
    result.append("PyTorch not installed")

try:
    import numpy
    result.append(f"NumPy: {numpy.__version__}")
except ImportError:
    result.append("NumPy not installed")

try:
    import cv2
    result.append(f"OpenCV: {cv2.__version__}")
except ImportError:
    result.append("OpenCV not installed")

with open(os.path.join("c:/holo", "env_result.txt"), "w") as f:
    for line in result:
        f.write(line + "\n")

print("\n".join(result))
