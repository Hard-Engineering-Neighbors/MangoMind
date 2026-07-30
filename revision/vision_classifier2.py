import cv2
import numpy as np
from ultralytics import YOLO
import argparse
import json
import time
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────
# PIXELS_PER_CM2 depends on your camera's focal length/sensor and its height
# above the conveyor (11 in here). It is NOT a universal constant — if the
# camera, lens, or mounting height ever changes, this must be re-measured.
#
# Run calibrate_camera.py once (camera mounted at the real 11" working height,
# a reference square of known size on the conveyor belt) to generate
# calibration.json. This script loads that file if present and only falls
# back to the hardcoded guess below if it's missing.
CALIBRATION_PATH = Path(__file__).parent / "calibration.json"
DEFAULT_PIXELS_PER_CM2 = 100.0  # placeholder — replace by running calibrate_camera.py


def load_calibration():
    if CALIBRATION_PATH.exists():
        data = json.loads(CALIBRATION_PATH.read_text())
        px_per_cm2 = data["pixels_per_cm2"]
        print(f"Loaded calibration: {px_per_cm2:.2f} px/cm^2 "
              f"(camera height: {data.get('camera_height_in', '?')} in)")
        return px_per_cm2
    print("Warning: no calibration.json found - using an UNCALIBRATED placeholder value. "
          "Run calibrate_camera.py before trusting any size output.")
    return DEFAULT_PIXELS_PER_CM2


PIXELS_PER_CM2 = load_calibration()


def pixel_to_cm2(pixel_area):
    return pixel_area / PIXELS_PER_CM2


# ─────────────────────────────────────────────────────────────────────────────
# CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────
# PNS/BAFS 13:2024-style tolerances. `defect_critical` (rot, fruit fly damage,
# etc.) is a hard override to the reject/processing grade regardless of size —
# it is not a "how much area" question the way cosmetic marks or lenticels are.
def classify_mango(cosmetic_cm2, lenticel_percent, has_critical_defect):
    if has_critical_defect:
        return "For Processing"
    if cosmetic_cm2 <= 1.0 and lenticel_percent == 0:
        return "Extra Class"
    if cosmetic_cm2 <= 5.0 and lenticel_percent <= 40.0:
        return "Class I"
    if cosmetic_cm2 <= 7.0 and lenticel_percent <= 40.0:
        return "Class II"
    return "For Processing"


# ─────────────────────────────────────────────────────────────────────────────
# CLASS NAME -> CATEGORY MAPPING
# ─────────────────────────────────────────────────────────────────────────────
# Built dynamically from model.names instead of assuming fixed integer IDs.
# The training dataset defines classes as:
#   defect_cosmetic, defect_critical, defect_lenticel, defect_necrotic, whole_mango
# Roboflow/Ultralytics assign IDs in that (alphabetical-ish) order, but relying
# on the literal integers is fragile - if the dataset is ever re-exported and
# the class order shifts, silent misclassification happens again. Match by name.
def build_category_map(names_dict):
    """Returns {cls_id: category} where category is one of
    'mango', 'cosmetic', 'critical', 'lenticel', 'necrotic'."""
    mapping = {}
    for cls_id, raw_name in names_dict.items():
        name = raw_name.lower()
        if "critical" in name:
            mapping[cls_id] = "critical"
        elif "necrotic" in name:
            mapping[cls_id] = "necrotic"
        elif "cosmetic" in name:
            mapping[cls_id] = "cosmetic"
        elif "lenticel" in name:
            mapping[cls_id] = "lenticel"
        elif "mango" in name:
            mapping[cls_id] = "mango"
        else:
            print(f"Warning: unrecognized class name '{raw_name}' (id {cls_id}) - ignored in scoring.")
    return mapping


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
            return  # Don't start drawing ROI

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


def accumulate_areas(result, category_map):
    """Sums pixel area per category for one inference result.
    Uses segmentation masks when available (accurate for irregular blemish
    shapes); falls back to bounding-box area only if the model has no mask
    head, which will overstate defect area - see the warning below."""
    areas = {"mango": 0.0, "cosmetic": 0.0, "critical": 0.0, "lenticel": 0.0, "necrotic": 0.0}

    if result.masks is not None:
        classes = result.boxes.cls.cpu().numpy()
        masks = result.masks.data.cpu().numpy()
        h, w = result.orig_shape
        for i, mask in enumerate(masks):
            cls_id = int(classes[i])
            category = category_map.get(cls_id)
            if category is None:
                continue
            mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            areas[category] += float(np.sum(mask_resized))
        return areas, True  # used masks

    if result.boxes is not None:
        classes = result.boxes.cls.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        for i, b in enumerate(boxes):
            cls_id = int(classes[i])
            category = category_map.get(cls_id)
            if category is None:
                continue
            area = (b[2] - b[0]) * (b[3] - b[1])
            areas[category] += float(area)
        return areas, False  # box fallback - less accurate, see warning at call site

    return areas, False


def main():
    global trigger_classification, button_rect

    print("=== Mango Vision Classifier ===")
    model_path = r"model\yoloV26s-segmentation.pt"
    print(f"Loading model from {model_path}...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    category_map = build_category_map(model.names)
    print(f"Class mapping: {category_map}")
    if model.task != "segment":
        print("Warning: this model was NOT trained for segmentation (model.task != 'segment'). "
              "Defect area will be computed from bounding boxes, which overstates the true "
              "area of irregular blemishes. Retrain with a '-seg' model for accurate sizing.")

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
        result = results[0]

        areas, used_masks = accumulate_areas(result, category_map)
        mango_area_px = areas["mango"]
        # Total blemish area = cosmetic + necrotic marks (both count toward the
        # "cosmetic_cm2" tolerance in classify_mango). Critical defects are
        # tracked separately since they override the grade instead of adding area.
        cosmetic_area_px = areas["cosmetic"] + areas["necrotic"]
        lenticel_area_px = areas["lenticel"]
        has_critical_defect = areas["critical"] > 0

        # To get the nice ultralytics visualization overlay:
        annotated_scan = result.plot()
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
                current_classification = classify_mango(cosmetic_cm2, lenticel_percent, has_critical_defect)
                display_stats = f"Cos: {cosmetic_cm2:.1f}cm2 | Len: {lenticel_percent:.1f}%"
                if has_critical_defect:
                    display_stats += " | CRITICAL DEFECT"
                if not used_masks:
                    display_stats += " | (box-fallback area, uncalibrated accuracy)"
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
