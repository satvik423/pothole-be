from ultralytics import YOLO

# Load once on server start
MODEL_PATH = "MODEL/best.pt"   # path to your trained YOLO weights
model = YOLO(MODEL_PATH)
