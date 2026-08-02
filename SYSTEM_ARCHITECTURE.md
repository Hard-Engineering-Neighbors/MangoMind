# MangoMind Automated Sorting System Architecture

This document provides a comprehensive overview of the MangoMind Automated Sorting System. It details the workflow, hardware integration, vision classification, and the web-based dashboard that make up the entire pipeline.

## System Overview

The MangoMind system is an automated, computer-vision-based conveyor sorting system for mangoes. It uses a YOLO segmentation model to analyze mangoes in real-time as they move down a conveyor belt, classifies them based on cosmetic and critical defects, and uses a robotic arm (ultraArm) to sort them into designated bins.

The system is decoupled into several main components:
1. **Hardware Controller & Orchestrator** (`system_controller.py`)
2. **Vision Classification Logic** (`vision_classifier2.py`)
3. **Camera Calibration Tool** (`calibrate_camera.py`)
4. **Real-time Web Dashboard** (Flask, HTML/JS/CSS)

---

## 1. Component Breakdown

### System Controller (`system_controller.py`)
This is the main entry point and "brain" of the automated system. It handles the following responsibilities:
- **Hardware Integration:** Connects to the ultraArm robotic arm and the conveyor belt using `pymycobot`.
- **Main Inference Loop:** Captures frames from the camera, runs the YOLO model to detect mangoes and blemishes, and tracks the mango's position.
- **Trigger Logic:** Defines a "trigger line" (the center of the camera frame). As a mango approaches this line from right to left, the system buffers multi-frame data. Once the mango crosses the line, it averages the accumulated data to make a highly accurate classification.
- **Sorting Execution:** Depending on the classification result, it stops the conveyor, triggers a specific sequence of movements for the robotic arm to push the mango into the correct bin, and then restarts the conveyor.
- **Web Server:** Spawns a background Flask server that provides an MJPEG video stream and Server-Sent Events (SSE) to power the frontend dashboard without blocking the main YOLO inference loop.

### Vision Classifier & Logic (`vision_classifier2.py`)
This component contains the core grading logic based on PNS/BAFS 13:2024-style tolerances.
- **Defect Accumulation:** It takes the YOLO segmentation masks for various classes (`mango`, `cosmetic`, `critical`, `lenticel`, `necrotic`) and calculates their total pixel areas.
- **Physical Size Conversion:** It converts pixel areas to physical square centimeters (`cm²`) using the calibration factor.
- **Grading Rules:**
  - **Critical Defect:** Overrides everything. Graded as **"For Processing"**.
  - **Extra Class:** Cosmetic ≤ 1.0 cm² AND Lenticel == 0%.
  - **Class I:** Cosmetic ≤ 5.0 cm² AND Lenticel ≤ 40%.
  - **Class II:** Cosmetic ≤ 7.0 cm² AND Lenticel ≤ 40%.
  - **Else:** Graded as **"For Processing"**.
  
*(Note: `vision_classifier2.py` can also be run as a standalone script for manual testing and grading using an interactive ROI selection tool).*

### Camera Calibration (`calibrate_camera.py`)
Because the camera height and lens focal length affect how many pixels make up a square centimeter, the system cannot rely on a hardcoded conversion factor.
- **Purpose:** A utility script to calibrate the camera's `pixels_per_cm2`.
- **Workflow:** The user places a reference square (e.g., 5x5 cm) on the conveyor at the production height (11 inches), clicks the four corners of the square in the live feed, and the script calculates the exact ratio.
- **Output:** Saves the calibration data to `calibration.json`, which is automatically read by the vision system.

### Web Dashboard
A real-time monitoring interface for operators.
- **Video Feed (`/video_feed`):** A lightweight MJPEG stream showing the live camera feed with YOLO bounding boxes, segmentation overlays, and classification text. The JPEG encoding happens in a dedicated background thread to prevent lag in the main inference loop.
- **Log Stream (`/log_stream`):** Uses Server-Sent Events (SSE) to push lightweight JSON payloads to the browser every time a mango is classified.
- **Frontend (`main.js`, `style.css`):** Connects to the SSE stream to increment counters for each grade and update a live scrolling log of sorted mangoes.

---

## 2. System Workflow

The following step-by-step workflow illustrates the lifecycle of a single mango moving through the system:

1. **Mango Enters Frame:** The conveyor moves a mango into the camera's field of view (moving from Right to Left).
2. **Detection & Tracking:** `system_controller.py` runs YOLO inference on every frame. It identifies the mango and its defects.
3. **Multi-Frame Accumulation:** As the mango approaches the center of the screen (the "trigger line"), the system begins accumulating the pixel areas of the mango and any defects. This averaging prevents a single blurry or obstructed frame from causing a misclassification.
4. **Trigger Event:** The center of the mango crosses the trigger line.
5. **Classification:** 
   - The system averages the accumulated frames.
   - It calculates the physical area of defects (cm²) and the percentage of lenticel coverage.
   - `classify_mango()` applies the grading rules to assign a class (e.g., "Class I").
6. **Dashboard Notification:** An SSE event is fired, instantly updating the web dashboard with the classification, timestamps, and defect stats.
7. **Robotic Sorting:**
   - If the mango is "Extra Class", it is allowed to pass to the end of the conveyor bin.
   - For all other classes, the system waits a specific `delay` (based on the distance to the target bin).
   - It stops the conveyor belt.
   - The ultraArm executes a pre-programmed movement set to push/sort the mango into Bin 1, Bin 2, or Bin 3.
   - The arm returns to home, and the conveyor belt restarts.
8. **Cooldown:** A brief cooldown period prevents the system from double-triggering on the trailing edge of the same mango.

---

## 3. Hardware Mapping & Bins

The system utilizes pre-programmed arm angles to route mangoes to specific physical locations:

- **Bin 1 (Class I):** Arm moves to `Y=-85.65`. Trigger delay: ~7.5 seconds.
- **Bin 2 (Class II):** Arm moves to a mid-point on the conveyor. Trigger delay: ~5.0 seconds.
- **Bin 3 (For Processing):** Arm moves to `Y=+237.06`. Trigger delay: ~3.0 seconds.
- **End Bin (Extra Class):** The arm does nothing, and the conveyor simply drops the mango off the end.

*(Delays are configured based on the conveyor belt speed and the physical distance from the camera center to the bins).*
