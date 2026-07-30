import cv2
import time
import argparse
import threading
from ultralytics import YOLO

try:
    from pymycobot.conveyor_api import ConveyorAPI
    from pymycobot.ultraArm import ultraArm
except ImportError:
    print("Warning: pymycobot not found. Simulation mode only.")
    ConveyorAPI = None
    ultraArm = None

from vision_classifier2 import build_category_map, accumulate_areas, classify_mango, pixel_to_cm2

# Movement Sets for the 3 Bins
MOVEMENT_SETS = {
    "1": { # Class I
        "label": "Set 1 (Class I) (Y=-85.65)",
        "angles": [
            [-26.95, -4.69, 45.76, -26.95],
            [-13.65, 64.75, 10.79, -13.65],
            [0.0, 0.0, 0.0, 0.0],
        ],
        "delay": 7.50  # Configure: seconds from camera center to Bin 1
    },
    "2": { # Class II
        "label": "Set 2 (Class II) (X=200.99,Y=10.0,Z=30.39 -> X=280.99,Y=59.9,Z=30.39)",
        "angles": [
            [18.66, -7.03, 43.97, 18.66],
            [9.48, 64.39, 10.02, 9.48],
            [0.0, 0.0, 0.0, 0.0],
        ],
        "delay": 5.0 # Configure: seconds from camera center to Bin 2
    },
    "3": { # For Processing
        "label": "Set 3 (For Processing) (Y=+237.06)",
        "angles": [
            [49.73, 22.9, 35.54, 49.73],
            [32.99, 62.9, 8.56, 24.99],
            [0.0, 0.0, 0.0, 0.0],
        ],
        "delay": 3.50 # Configure: seconds from camera center to Bin 3
    },
}

CLASS_TO_SET = {
    "Class I": "1",
    "Class II": "2",
    "For Processing": "3"
    # "Extra Class" does nothing, falls into the end bin.
}

# Global state to prevent processing the same mango multiple times
is_sorting = False

def execute_sorting_sequence(arm, conveyor, movement_set):
    global is_sorting
    
    delay = movement_set["delay"]
    print(f"Waiting for {delay} seconds for mango to reach the bin...")
    time.sleep(delay)
    
    print("Stopping conveyor belt.")
    if conveyor:
        conveyor.stop()
    else:
        print("[SIMULATION] Conveyor stopped.")
        
    time.sleep(0.5) # ensure it comes to a full stop
    
    print(f"Executing arm sequence: {movement_set['label']}")
    if arm:
        for angles in movement_set["angles"]:
            arm.set_angles(angles, 50)
            time.sleep(1.5) # Wait for arm to complete movement
    else:
        for angles in movement_set["angles"]:
            print(f"[SIMULATION] Moving arm to {angles}")
            time.sleep(1.0)
            
    print("Restarting conveyor belt.")
    if conveyor:
        # Assuming speed 60 and direction 1 (forward), adjust if necessary
        conveyor.set_motor_direction(1)
        time.sleep(0.05)
        conveyor.set_motor_speed(60)
    else:
        print("[SIMULATION] Conveyor started.")
        
    # Cool down before processing next mango to avoid double triggers
    time.sleep(2)
    is_sorting = False
    print("Ready for next mango.")


roi = None
drawing = False
ix, iy = -1, -1
temp_roi = None

def mouse_callback(event, x, y, flags, param):
    global ix, iy, drawing, roi, temp_roi
    
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        temp_roi = None
        
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            temp_roi = (min(ix, x), min(iy, y), abs(x - ix), abs(y - iy))
            
    elif event == cv2.EVENT_LBUTTONUP:
        if drawing:
            drawing = False
            if abs(x - ix) > 10 and abs(y - iy) > 10:
                roi = (min(ix, x), min(iy, y), abs(x - ix), abs(y - iy))
            else:
                roi = None
            temp_roi = None

def main():
    global is_sorting
    
    parser = argparse.ArgumentParser(description="Automated Mango Sorting System")
    parser.add_argument("--camera", type=int, default=1, help="Camera index")
    parser.add_argument("--arm_port", type=str, default="COM5", help="ultraArm COM port")
    parser.add_argument("--conveyor_port", type=str, default="COM4", help="Conveyor COM port")
    parser.add_argument("--simulate", action="store_true", help="Run without hardware connection")
    args = parser.parse_args()

    # --- Hardware Initialization ---
    arm = None
    conveyor = None
    if not args.simulate:
        try:
            print(f"Connecting to ultraArm on {args.arm_port}...")
            if ultraArm:
                arm = ultraArm(args.arm_port, 115200)
                arm.go_zero() # Move to home position
                time.sleep(2)
        except Exception as e:
            print(f"Failed to connect to arm: {e}")

        try:
            print(f"Connecting to conveyor on {args.conveyor_port}...")
            if ConveyorAPI:
                conveyor = ConveyorAPI(args.conveyor_port, 115200)
                print("Starting conveyor...")
                conveyor.set_motor_direction(1)
                time.sleep(0.05)
                conveyor.set_motor_speed(60)
        except Exception as e:
            print(f"Failed to connect to conveyor: {e}")
    else:
        print("Running in hardware simulation mode.")

    # --- Vision Initialization ---
    model_path = r"model\yoloV26s-segmentation.pt"
    # Fallback if the path is relative to the parent dir
    import os
    if not os.path.exists(model_path):
        model_path = r"..\model\yoloV26s-segmentation.pt"
        
    print(f"Loading YOLO model from {model_path}...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    category_map = build_category_map(model.names)
    
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: Could not open camera {args.camera}.")
        return

    cv2.namedWindow('Automated Mango Sorter')
    cv2.setMouseCallback('Automated Mango Sorter', mouse_callback)

    # Trigger Line X-coordinate
    # We trigger when the mango's bounding box center moves from right to left across this line.
    ret, frame = cap.read()
    if not ret:
        return
    frame_width = frame.shape[1]
    trigger_line_x = frame_width // 2  # Center of the screen
    
    print("\nSystem ready! Mangoes should move from Right to Left.")
    print(f"Tracking trigger line at X={trigger_line_x}")
    print("Press 'q' to quit.\n")

    current_class_display = ""
    display_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        display_frame = frame.copy()
        
        # Determine the area to scan
        global roi, temp_roi
        if roi and roi[2] > 0 and roi[3] > 0:
            rx, ry, rw, rh = roi
            scan_frame = frame[ry:ry+rh, rx:rx+rw]
        else:
            scan_frame = frame
            rx, ry = 0, 0
            
        # Run inference
        results = model(scan_frame, verbose=False)
        result = results[0]
        
        # Analyze mango center to trigger classification
        mango_center_x = None
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            for i, b in enumerate(boxes):
                cls_id = int(classes[i])
                category = category_map.get(cls_id)
                if category == "mango":
                    # Center of this mango's bounding box relative to full frame
                    mango_center_x = rx + (b[0] + b[2]) / 2.0
                    break
        
        # Draw trigger line
        color = (0, 0, 255) if is_sorting else (0, 255, 0)
        cv2.line(display_frame, (trigger_line_x, 0), (trigger_line_x, frame.shape[0]), color, 2)
        
        # Trigger Condition: Mango center has crossed the trigger line (moving right to left)
        if mango_center_x is not None and not is_sorting:
            if mango_center_x < trigger_line_x:
                is_sorting = True
                
                # We have our trigger! Calculate classification
                areas, _ = accumulate_areas(result, category_map)
                mango_area_px = areas["mango"]
                cosmetic_area_px = areas["cosmetic"] + areas["necrotic"]
                lenticel_area_px = areas["lenticel"]
                has_critical_defect = areas["critical"] > 0
                
                if mango_area_px > 0:
                    cosmetic_cm2 = pixel_to_cm2(cosmetic_area_px)
                    lenticel_percent = (lenticel_area_px / mango_area_px) * 100
                    classification = classify_mango(cosmetic_cm2, lenticel_percent, has_critical_defect)
                    
                    print(f"Triggered! Classified as: {classification}")
                    current_class_display = classification
                    display_time = time.time()
                    
                    if classification == "Extra Class":
                        print("Extra Class - letting it pass to end bin.")
                        # Reset is_sorting quickly since no arm action is needed
                        threading.Timer(2.0, lambda: globals().update(is_sorting=False)).start()
                    else:
                        set_id = CLASS_TO_SET.get(classification)
                        if set_id:
                            movement_set = MOVEMENT_SETS[set_id]
                            # Spawn thread to handle delay and hardware control
                            threading.Thread(target=execute_sorting_sequence, args=(arm, conveyor, movement_set)).start()
                        else:
                            is_sorting = False

        # Draw overlays
        annotated_scan = result.plot()
        if roi and roi[2] > 0 and roi[3] > 0:
            display_frame[ry:ry+rh, rx:rx+rw] = cv2.addWeighted(display_frame[ry:ry+rh, rx:rx+rw], 0.4, annotated_scan, 0.6, 0)
            cv2.rectangle(display_frame, (rx, ry), (rx+rw, ry+rh), (255, 0, 0), 2)
            cv2.putText(display_frame, "Focus Area", (rx, max(15, ry - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        else:
            display_frame = cv2.addWeighted(display_frame, 0.4, annotated_scan, 0.6, 0)
            
        # Draw temporary orange ROI while dragging
        if temp_roi:
            tx, ty, tw, th = temp_roi
            cv2.rectangle(display_frame, (tx, ty), (tx+tw, ty+th), (0, 165, 255), 2)

        if time.time() - display_time < 3.0 and current_class_display:
            cv2.putText(display_frame, f"Last Class: {current_class_display}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            
        if is_sorting:
            cv2.putText(display_frame, "PROCESSING / SORTING...", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        cv2.imshow('Automated Mango Sorter', display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if conveyor:
        conveyor.stop()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
