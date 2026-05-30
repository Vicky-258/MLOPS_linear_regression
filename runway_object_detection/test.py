from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

model.predict(
    source="/mnt/v_drive/Codes/runway_object_detection/Dataset/000000005037.jpg",
    conf=0.3,
    save=True
)