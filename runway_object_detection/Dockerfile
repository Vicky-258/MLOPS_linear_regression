FROM python:3.12-slim

WORKDIR /app

# OpenCV runtime dependencies
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libgl1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libxcb1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# YOLO dependencies
RUN pip install --no-cache-dir \
    ultralytics \
    opencv-python-headless

# Application files
COPY runs/detect/train/weights/best.pt .
COPY main.py .

CMD ["python", "main.py"]