from ultralytics import YOLO

# Load pretrained yolo model
model = YOLO("yolo12n-obb.pt") # later compare to yolo12n-obb.yaml

# Train the model
results = model.train(data=r"C:\Users\Hanyu\Documents\Master_Aalen\Masterarbeit\MA_ALPR_Code\ALPR_First_Tryouts\dataset_YOLO_oriented_bb\data1.yaml", epochs=100, imgsz=640)


