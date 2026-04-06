from ultralytics import YOLO


"""model = YOLO("./runs/detect/train2/weights/best.pt")

metrics = model.val(iou = 0.7)
metrics1 = model.val(iou = 0.8)
metrics0 = model.val(iou = 0.6)
print(metrics, metrics1, metrics0)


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
print(f"Model size (FP32): {model_size_mb:.2f} MB")"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Load CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# Normalize images (0–255 → 0–1)
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Build a simple CNN model
model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")  # 10 classes
])

# Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train the model
model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1
)

# Evaluate the model
test_loss, test_acc = model.evaluate(x_test, y_test)
print("Test accuracy:", test_acc)
