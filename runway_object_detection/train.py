from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="YOLODataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    workers=0,
    patience=20,
    degrees=0,
    scale=0.1,
    mosaic=0.0
)