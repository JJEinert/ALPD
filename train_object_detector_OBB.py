from ultralytics import YOLO

# Create a new YOLO model from scratch
model = YOLO("yolo26n-obb.pt")

"""# load best model from prior training
model = YOLO("./runs/detect/train3/weights/best.pt")"""

# Train the model on all types of LPs
results = model.train(data=r"C:\Users\Hanyu\Documents\Master_Aalen\Masterarbeit\MA_ALPR_Code\ALPR_First_Tryouts\dataset_YOLO_oriented_bb\data1.yaml", epochs=100, imgsz=640)




