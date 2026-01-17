from ultralytics import YOLO


"""model = YOLO("./runs/detect/train2/weights/best.pt")

metrics = model.val(iou = 0.7)
metrics1 = model.val(iou = 0.8)
metrics0 = model.val(iou = 0.6)
print(metrics, metrics1, metrics0)"""


from ultralytics import YOLO
import torch


model = YOLO("yolo11n-obb.yaml") #YOLO("./runs/obb/train7/weights/best.pt")

# Get the underlying PyTorch model
torch_model = model.model

# Number of parameters
num_params = sum(p.numel() for p in torch_model.parameters())
num_trainable = sum(p.numel() for p in torch_model.parameters() if p.requires_grad)

# Model size in MB (FP32)
model_size_mb = num_params * 4 / (1024 ** 2)

print(f"Total parameters: {num_params:,}")
print(f"Trainable parameters: {num_trainable:,}")
print(f"Model size (FP32): {model_size_mb:.2f} MB")