from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image 
from rembg import remove
import os

model = YOLO('../models/yolo11n.pt')

video_path = '../images/walking.mp4'

vid = cv2.VideoCapture(video_path)

count = 0
success = True

while success:
    success, image = vid.read()
    if success:
        results = model(image)
        boxes = []
        
        img_name = f"frames/frame_count_{count}.png"
        cv2.imwrite(img_name, image)

        for result in results:
            boxes.append(result.boxes.xyxy)
            result.save(filename="result.jpg")
            
        original_img = cv2.imread(img_name)

        height,width = original_img.shape[:2]

        print(height, width)

        canvas = np.zeros((height,width,4), dtype=np.uint8)

        for i, box_tensor in enumerate(boxes):
            for j, box in enumerate(box_tensor):
                x1, y1, x2, y2 = map(int, box)
                x1 = max(0, x1)
                y1 = max(0, y1) 
                x2 = min(width, x2)
                y2 = min(height, y2)
                
                alpha = np.full((y2-y1, x2-x1), 25 )  # alpha is 0-255
                canvas[y1:y2, x1:x2, :3] = original_img[y1:y2, x1:x2]
                canvas[y1:y2, x1:x2, 3] = alpha
            
        cv2.imwrite(f"detections/detections_only_{count}.png", canvas)
    
        count +=1
vid.release()

# Compose all detections into a single image using alpha compositing
input_dir = "detections"
files = [f for f in os.listdir(input_dir) if f.lower().endswith('.png')]
files.sort()

if files:
    # Initialize canvas from first image
    first = cv2.imread(os.path.join(input_dir, files[0]), cv2.IMREAD_UNCHANGED)
    if first is None:
        raise RuntimeError("Failed to read first detection image")
    if first.shape[2] == 3:
        first = cv2.cvtColor(first, cv2.COLOR_BGR2BGRA)
    H, W = first.shape[:2]
    comp = np.zeros((H, W, 4), dtype=np.float32)
    comp[:, :, :3] = 0
    comp[:, :, 3] = 0

    for name in files:
        img = cv2.imread(os.path.join(input_dir, name), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.shape[:2] != (H, W):
            # Skip mismatched sizes to avoid artifacts
            continue
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

        C = img[:, :, :3].astype(np.float32)
        A = (img[:, :, 3].astype(np.float32)) / 255.0

        c = comp[:, :, :3]
        a = comp[:, :, 3]

        out_a = A + a * (1.0 - A)
        # Avoid division by zero
        mask = out_a > 1e-6
        out_c = c.copy()
        out_c[mask] = (C[mask] * A[mask, None] + c[mask] * a[mask, None] * (1.0 - A[mask, None])) / out_a[mask, None]

        comp[:, :, :3] = out_c
        comp[:, :, 3] = out_a
        print(f"comping frame: {name} ")

    # Convert back to 8-bit and save
    comp[:, :, :3] = np.clip(comp[:, :, :3], 0, 255)
    comp[:, :, 3] = np.clip(comp[:, :, 3] * 255.0, 0, 255)
    comp8 = comp.astype(np.uint8)
    cv2.imwrite("final.png", cv2.cvtColor(comp8, cv2.COLOR_BGRA2BGR))
        