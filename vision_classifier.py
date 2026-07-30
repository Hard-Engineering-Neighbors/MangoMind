import cv2
import numpy as np
from ultralytics import YOLO
import argparse
import time

# Calibration factor: 1 cm^2 = X pixels
PIXELS_PER_CM2 = 100.0

def pixel_to_cm2(pixel_area):
    return pixel_area / PIXELS_PER_CM2

def classify_mango(cosmetic_cm2, lenticel_percent):
    if cosmetic_cm2 <= 1.0 and lenticel_percent == 0:
        return "Extra Class"
    if cosmetic_cm2 <= 5.0 and lenticel_percent <= 40.0:
        return "Class I"
    if cosmetic_cm2 <= 7.0 and lenticel_percent <= 40.0:
        return "Class II"
    return "For Processing"

# ROI and Interaction State
roi = None
drawing = False
ix, iy = -1, -1
temp_roi = None
trigger_classification = False

# Button definition [x, y, w, h] - will be updated once we know frame size
button_rect = [10, 10, 150, 40] 

def mouse_callback(event, x, y, flags, param):
    global ix, iy, drawing, roi, temp_roi, trigger_classification

    # Check if click is inside the "Classify" button
    if event == cv2.EVENT_LBUTTONDOWN:
        bx, by, bw, bh = button_rect
        if bx <= x <= bx + bw and by <= y <= by + bh:
            trigger_classification = True
            return # Don't start drawing ROI

    # Start drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        temp_roi = None

    # Update drawing box
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            temp_roi = (min(ix, x), min(iy, y), abs(x - ix), abs(y - iy))

    # Finish drawing
    elif event == cv2.EVENT_LBUTTONUP:
        if drawing:
            drawing = False
            if abs(x - ix) > 10 and abs(y - iy) > 10:
                roi = (min(ix, x), min(iy, y), abs(x - ix), abs(y - iy))
            else:
                # If clicked without dragging, clear ROI (scan full screen)
                roi = None
            temp_roi = None

def main():
    global trigger_classification, button_rect
    
    print("=== Mango Vision Classifier ===")
    model_path = r"model\yolov26_version2.pt"
    print(f"Loading model from {model_path}...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    parser = argparse.ArgumentParser(description="Mango Scanner")
    parser.add_argument("--camera", type=int, default=1, help="Camera index")
    args = parser.parse_args()

    print(f"Connecting to camera {args.camera}...")
    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        print("Error: Could not open the camera.")
        return

    cv2.namedWindow('Mango Scanner')
    cv2.setMouseCallback('Mango Scanner', mouse_callback)

    print("\n--- INSTRUCTIONS ---")
    print("1. Drag the mouse on the video feed to draw a focus area (ROI).")
    print("2. The model will ONLY scan inside this blue rectangle.")
    print("3. Click once anywhere to clear the focus area and scan the whole frame.")
    print("4. Click the 'CLASSIFY' button on screen to classify the current mango.")
    print("5. Press 'q' to quit the application.")
    print("--------------------\n")

    current_classification = ""
    classification_time = 0
    display_stats = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from camera.")
            break
            
        display_frame = frame.copy()
        
        # Position button at top right
        h, w = frame.shape[:2]
        button_rect = [w - 160, 10, 150, 40]
        bx, by, bw, bh = button_rect
        
        # Determine the area to scan
        if roi and roi[2] > 0 and roi[3] > 0:
            rx, ry, rw, rh = roi
            scan_frame = frame[ry:ry+rh, rx:rx+rw]
        else:
            scan_frame = frame
            rx, ry = 0, 0
            
        # Run inference
        results = model(scan_frame, verbose=False)
        
        # Draw bounding boxes and masks on display_frame
        mango_area_px = 0
        cosmetic_area_px = 0
        lenticel_area_px = 0
        
        if results[0].masks is not None:
            names = model.names
            masks = results[0].masks.data.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()
            
            for i, mask in enumerate(masks):
                cls_id = int(classes[i])
                cls_name = names[cls_id].lower()
                
                # Resize mask to scan_frame dimensions
                mask_resized = cv2.resize(mask, (scan_frame.shape[1], scan_frame.shape[0]), interpolation=cv2.INTER_NEAREST)
                area = np.sum(mask_resized)
                
                if "mango" in cls_name or cls_id == 0:
                    mango_area_px += area
                elif "cosmetic" in cls_name or "necrotic" in cls_name or cls_id == 1:
                    cosmetic_area_px += area
                elif "lenticel" in cls_name or cls_id == 2:
                    lenticel_area_px += area
        elif results[0].boxes is not None:
            # Fallback for object detection models (no segmentation masks)
            names = model.names
            boxes = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()
            
            for i, b in enumerate(boxes):
                cls_id = int(classes[i])
                cls_name = names[cls_id].lower()
                
                # Calculate area of the bounding box: width * height
                area = (b[2] - b[0]) * (b[3] - b[1])
                
                if "mango" in cls_name or cls_id == 0:
                    mango_area_px += area
                elif "cosmetic" in cls_name or "necrotic" in cls_name or cls_id == 1:
                    cosmetic_area_px += area
                elif "lenticel" in cls_name or cls_id == 2:
                    lenticel_area_px += area

                # Visualization of mask on display frame (optional green tint for mango, etc)
                # For simplicity, we just use the ultralytics plotter and overlay it back
        
        # To get the nice ultralytics visualization overlay:
        annotated_scan = results[0].plot()
        if roi and roi[2] > 0 and roi[3] > 0:
            display_frame[ry:ry+rh, rx:rx+rw] = annotated_scan
            cv2.rectangle(display_frame, (rx, ry), (rx+rw, ry+rh), (255, 0, 0), 2)
            cv2.putText(display_frame, "Focus Area", (rx, max(15, ry - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        else:
            display_frame = annotated_scan

        # Handle classification button click
        if trigger_classification:
            trigger_classification = False
            if mango_area_px > 0:
                cosmetic_cm2 = pixel_to_cm2(cosmetic_area_px)
                lenticel_percent = (lenticel_area_px / mango_area_px) * 100
                current_classification = classify_mango(cosmetic_cm2, lenticel_percent)
                display_stats = f"Cos: {cosmetic_cm2:.1f}cm2 | Len: {lenticel_percent:.1f}%"
                classification_time = time.time()
                print(f"Classified: {current_classification} ({display_stats})")
            else:
                current_classification = "No mango detected"
                display_stats = ""
                classification_time = time.time()
                print("Classified: No mango detected")

        # Draw the Classify Button
        cv2.rectangle(display_frame, (bx, by), (bx + bw, by + bh), (0, 165, 255), -1)
        cv2.putText(display_frame, "CLASSIFY", (bx + 20, by + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Show classification result for 5 seconds
        if time.time() - classification_time < 5.0 and current_classification:
            cv2.rectangle(display_frame, (10, h - 80), (450, h - 10), (0, 0, 0), -1)
            cv2.putText(display_frame, f"Result: {current_classification}", (20, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            if display_stats:
                cv2.putText(display_frame, display_stats, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        # Draw temporary orange ROI while dragging
        if temp_roi:
            tx, ty, tw, th = temp_roi
            cv2.rectangle(display_frame, (tx, ty), (tx+tw, ty+th), (0, 165, 255), 2)

        cv2.imshow('Mango Scanner', display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
