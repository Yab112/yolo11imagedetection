from ultralytics import YOLO

# Load your PyTorch YOLO model
model = YOLO("yolo11n.pt")

# Export it to ONNX format
model.export(format="onnx", opset=12)
