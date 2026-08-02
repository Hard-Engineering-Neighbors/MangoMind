import cv2
import numpy as np
import time
import queue
import argparse
import datetime
import threading
from pathlib import Path
from ultralytics import YOLO
from flask import Flask, Response, render_template, stream_with_context

try:
    from pymycobot.conveyor_api import ConveyorAPI
    from pymycobot.ultraArm import ultraArm
except ImportError:
    print("Warning: pymycobot not found. Simulation mode only.")
    ConveyorAPI = None
    ultraArm = None

from vision_classifier2 import build_category_map, accumulate_areas, classify_mango, pixel_to_cm2

# ─────────────────────────────────────────────────────────────────────────────
# FLASK WEB SERVER
# Runs in a background thread. Provides:
#   /              → dashboard HTML
#   /video_feed    → MJPEG stream of the annotated frame
#   /log_stream    → SSE stream of classification events
#
# FPS note: JPEG encoding is done in a dedicated thread (not the main loop)
# so the YOLO inference loop is never blocked by web I/O.
# ─────────────────────────────────────────────────────────────────────────────
_latest_frame = None            # bytes (JPEG) – set by the encoder thread
_frame_lock   = threading.Lock()
_frame_queue  = queue.Queue(maxsize=2)  # raw BGR frames from the main loop
_sse_clients: list[queue.Queue] = []   # one queue per connected browser tab
_sse_lock = threading.Lock()

# Templates are in the same directory as this script
_TEMPLATE_DIR = str(Path(__file__).parent / "templates")
_STATIC_DIR   = str(Path(__file__).parent / "static")

app = Flask(__name__, template_folder=_TEMPLATE_DIR, static_folder=_STATIC_DIR)
app.logger.disabled = True   # silence Flask request logs in the terminal


import logging
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)  # only show errors, not every HTTP request


def _encoder_thread():
    """Background thread: pulls raw BGR frames from _frame_queue,
    encodes them as JPEG, and stores the result in _latest_frame.
    Runs independently of the main YOLO loop — zero latency impact."""
    global _latest_frame
    while True:
        frame_bgr = _frame_queue.get()   # blocks until a frame arrives
        if frame_bgr is None:
            break  # sentinel: shut down
        ret, buf = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ret:
            with _frame_lock:
                _latest_frame = buf.tobytes()


def _web_push_frame(frame_bgr):
    """Drop a frame into the encoder queue (non-blocking — never stalls the main loop)."""
    try:
        _frame_queue.put_nowait(frame_bgr)   # discard if encoder is behind
    except queue.Full:
        pass


def _web_push_scan(classification, cosmetic_cm2, lenticel_percent, has_critical_defect):
    """Broadcast a scan event to all connected SSE clients."""
    import json
    payload = json.dumps({
        "classification":    classification,
        "cosmetic_cm2":      round(cosmetic_cm2, 2),
        "lenticel_percent":  round(lenticel_percent, 1),
        "has_critical_defect": has_critical_defect,
        "timestamp":         datetime.datetime.now().isoformat(),
    })
    event = f"event: scan\ndata: {payload}\n\n"
    with _sse_lock:
        for q in _sse_clients:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    def gen():
        while True:
            with _frame_lock:
                frame = _latest_frame
            if frame:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.033)  # ~30 fps
    return Response(stream_with_context(gen()),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/log_stream')
def log_stream():
    q = queue.Queue(maxsize=50)
    with _sse_lock:
        _sse_clients.append(q)

    def gen():
        # Send initial heartbeat so browser knows connection is live
        yield "event: heartbeat\ndata: ok\n\n"
        try:
            while True:
                try:
                    msg = q.get(timeout=15)  # send heartbeat if idle
                    yield msg
                except queue.Empty:
                    yield "event: heartbeat\ndata: ok\n\n"
        except GeneratorExit:
            pass
        finally:
            with _sse_lock:
                try:
                    _sse_clients.remove(q)
                except ValueError:
                    pass

    return Response(stream_with_context(gen()),
                    mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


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
        "delay": 3.00 # Configure: seconds from camera center to Bin 3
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
    parser.add_argument("--arm_port", type=str, default="COM4", help="ultraArm COM port")
    parser.add_argument("--conveyor_port", type=str, default="COM5", help="Conveyor COM port")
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
    
    # Try to open the requested camera index; in simulate mode, auto-probe 0-3 if it fails
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        if args.simulate:
            print(f"Camera {args.camera} not found. Probing indices 0-3...")
            for idx in range(4):
                cap = cv2.VideoCapture(idx)
                if cap.isOpened():
                    print(f"Using camera index {idx}.")
                    break
            else:
                cap = None  # No camera found — use placeholder frame
                print("No camera found. Using a blank placeholder frame for the web feed.")
        else:
            print(f"Error: Could not open camera {args.camera}.")
            return

    # Build a placeholder black frame for when no camera is available
    PLACEHOLDER_FRAME = None
    if cap is None:
        PLACEHOLDER_FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(PLACEHOLDER_FRAME, "No Camera (Simulate Mode)", (80, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 100, 100), 2)

    cv2.namedWindow('Automated Mango Sorter')
    cv2.setMouseCallback('Automated Mango Sorter', mouse_callback)

    # Trigger Line X-coordinate
    # We trigger when the mango's bounding box center moves from right to left across this line.

    if cap is not None:
        ret, frame = cap.read()
        if not ret:
            frame = PLACEHOLDER_FRAME
    else:
        frame = PLACEHOLDER_FRAME
    frame_width = frame.shape[1]
    trigger_line_x = frame_width // 2  # Center of the screen
    
    print("\nSystem ready! Mangoes should move from Right to Left.")
    print(f"Tracking trigger line at X={trigger_line_x}")
    print("Press 'q' to quit.\n")

    current_class_display = ""
    display_time = 0

    # Multi-frame accumulation buffer
    # Collects raw pixel-area measurements while the mango approaches the trigger line.
    # When the mango crosses, these are averaged and classified once.
    _accum_buf = {"mango": [], "cosmetic": [], "lenticel": [], "critical": []}
    _mango_approaching = False

    while True:
        if cap is not None:
            ret, frame = cap.read()
            if not ret:
                break
        else:
            # No camera — use placeholder and simulate at ~30fps
            frame = PLACEHOLDER_FRAME.copy()
            time.sleep(0.033)
            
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
        
        # Multi-frame accumulation + trigger logic
        if mango_center_x is not None and not is_sorting:
            # Compute segmentation areas for this frame
            areas, _ = accumulate_areas(result, category_map)

            if mango_center_x >= trigger_line_x and areas["mango"] > 0:
                # Mango is approaching but hasn't crossed yet — accumulate
                _accum_buf["mango"].append(areas["mango"])
                _accum_buf["cosmetic"].append(areas["cosmetic"] + areas["necrotic"])
                _accum_buf["lenticel"].append(areas["lenticel"])
                _accum_buf["critical"].append(1 if areas["critical"] > 0 else 0)
                _mango_approaching = True

            elif mango_center_x < trigger_line_x:
                # Mango crossed the trigger line — classify using averaged data
                is_sorting = True

                # Include this final frame in the buffer if valid
                if areas["mango"] > 0:
                    _accum_buf["mango"].append(areas["mango"])
                    _accum_buf["cosmetic"].append(areas["cosmetic"] + areas["necrotic"])
                    _accum_buf["lenticel"].append(areas["lenticel"])
                    _accum_buf["critical"].append(1 if areas["critical"] > 0 else 0)

                n_frames = len(_accum_buf["mango"])
                if n_frames > 0:
                    avg_mango_px    = sum(_accum_buf["mango"])    / n_frames
                    avg_cosmetic_px = sum(_accum_buf["cosmetic"]) / n_frames
                    avg_lenticel_px = sum(_accum_buf["lenticel"]) / n_frames
                    has_critical_defect = sum(_accum_buf["critical"]) > n_frames / 2  # majority

                    cosmetic_cm2 = pixel_to_cm2(avg_cosmetic_px)
                    lenticel_percent = (avg_lenticel_px / avg_mango_px) * 100
                    classification = classify_mango(cosmetic_cm2, lenticel_percent, has_critical_defect)

                    print(f"Triggered! Classified as: {classification} (averaged over {n_frames} frames)")
                    current_class_display = classification
                    display_time = time.time()

                    # Push classification data to the web dashboard
                    _web_push_scan(classification, cosmetic_cm2, lenticel_percent, has_critical_defect)

                    if classification == "Extra Class":
                        print("Extra Class - letting it pass to end bin.")
                        threading.Timer(2.0, lambda: globals().update(is_sorting=False)).start()
                    else:
                        set_id = CLASS_TO_SET.get(classification)
                        if set_id:
                            movement_set = MOVEMENT_SETS[set_id]
                            threading.Thread(target=execute_sorting_sequence, args=(arm, conveyor, movement_set)).start()
                        else:
                            is_sorting = False
                else:
                    # No accumulated data (edge case) — skip this trigger
                    is_sorting = False

                # Reset buffer for the next mango
                _accum_buf = {"mango": [], "cosmetic": [], "lenticel": [], "critical": []}
                _mango_approaching = False

        elif _mango_approaching and not is_sorting:
            # Mango disappeared from frame without crossing — reset buffer
            _accum_buf = {"mango": [], "cosmetic": [], "lenticel": [], "critical": []}
            _mango_approaching = False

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

        # Push the annotated frame to the web dashboard (MJPEG stream)
        _web_push_frame(display_frame)

        cv2.imshow('Automated Mango Sorter', display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if conveyor:
        conveyor.stop()
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Start the JPEG encoder thread (decouples web I/O from YOLO inference)
    enc = threading.Thread(target=_encoder_thread, daemon=True)
    enc.start()

    # Start Flask web server in a background thread so it doesn't block the main loop
    flask_thread = threading.Thread(
        target=lambda: app.run(host='0.0.0.0', port=5000, threaded=True, use_reloader=False),
        daemon=True
    )
    flask_thread.start()
    print("\n\U0001f310 Web dashboard running at http://localhost:5000")
    main()
