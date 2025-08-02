import torch
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch.serialization
from ultralytics import YOLO

# 1. Load the YOLO model using ultralytics
model = YOLO('yolo11n.onnx')

# 2. Load the image
image_path = 'image.png'

# 3. Run inference using ultralytics
results = model(image_path)

# 4. Process and display results
fig, ax = plt.subplots(1)
image = Image.open(image_path)
ax.imshow(image)

# Get the first result (assuming single image)
result = results[0]

print("=" * 60)
print("YOLOv11n PREDICTION RESULTS")
print("=" * 60)

# Store predictions for detailed output
predictions = []

# Draw bounding boxes and collect predictions
for i, box in enumerate(result.boxes):
    # Get box coordinates
    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
    confidence = box.conf[0].cpu().numpy()
    class_id = int(box.cls[0].cpu().numpy())
    
    # Get class name if available
    class_name = result.names.get(class_id, f"Class {class_id}")
    
    # Store prediction details
    prediction = {
        'id': i + 1,
        'class_id': class_id,
        'class_name': class_name,
        'confidence': confidence,
        'bbox': [x1, y1, x2, y2]
    }
    predictions.append(prediction)
    
    # Draw rectangle
    rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, 
                           linewidth=2, edgecolor='red', facecolor='none')
    ax.add_patch(rect)
    
    # Add label with class name
    label_text = f"{class_name}: {confidence:.3f}"
    ax.text(x1, y1-5, label_text, 
            color='white', fontsize=10, backgroundcolor='red',
            bbox=dict(boxstyle="round,pad=0.3", facecolor='red', alpha=0.8))

# Print detailed results
print(f"Total objects detected: {len(predictions)}")
print()

if predictions:
    print("DETAILED PREDICTIONS:")
    print("-" * 40)
    for pred in predictions:
        print(f"Object {pred['id']}:")
        print(f"  Class: {pred['class_name']} (ID: {pred['class_id']})")
        print(f"  Confidence: {pred['confidence']:.3f} ({pred['confidence']*100:.1f}%)")
        print(f"  Bounding Box: [{pred['bbox'][0]:.1f}, {pred['bbox'][1]:.1f}, {pred['bbox'][2]:.1f}, {pred['bbox'][3]:.1f}]")
        print(f"  Box Size: {pred['bbox'][2]-pred['bbox'][0]:.1f} x {pred['bbox'][3]-pred['bbox'][1]:.1f} pixels")
        print()
else:
    print("No objects detected in the image.")

print("=" * 60)

plt.axis('off')
plt.title("YOLOv11n Object Detection Results")
plt.tight_layout()
plt.show()