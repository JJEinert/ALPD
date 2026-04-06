from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

metrics = model.val(
    data="data.yaml",
    split="test",
    conf=0.001,
    iou=0.6
)

print(metrics)