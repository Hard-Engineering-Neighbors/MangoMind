# MangoMind: Automated Mango Sorting System

MangoMind is an AI-powered hardware-software system designed for real-time classification and automated sorting of mangoes. It leverages a YOLO segmentation model to detect and analyze surface defects, and integrates with a conveyor belt and a robotic arm (ultraArm) to physically sort the mangoes into appropriate bins based on established grading standards (PNS/BAFS).

## 🌟 Features

*   **Real-time AI Vision:** Uses a YOLO segmentation model to detect the whole mango and various defect types (cosmetic, necrotic, lenticel, critical).
*   **Physical Sorting Integration:** Controls a conveyor belt and an ultraArm robotic arm (via `pymycobot`) to route mangoes to designated bins based on their classification.
*   **Accurate Size Mapping:** Includes a camera calibration tool to accurately convert pixel areas to real-world cm², ensuring grading follows physical standards.
*   **Live Web Dashboard:** A Flask-based web interface (`http://localhost:5000`) provides a live MJPEG video feed with segmentation overlays, real-time classification logs via SSE (Server-Sent Events), and active counting.
*   **Simulation Mode:** Can run entirely in software (`--simulate`) for testing and development without requiring the physical hardware.

## 🥭 Classification Standards

The system classifies mangoes into four categories based on the surface area of defects (cosmetic/necrotic) and the percentage of lenticel coverage:

1.  **Extra Class:** Near perfect. Cosmetic defects ≤ 1.0 cm² and 0% lenticel. Passes straight through to the end bin.
2.  **Class I:** Cosmetic defects ≤ 5.0 cm² and lenticel ≤ 40%. Routed to Bin 1.
3.  **Class II:** Cosmetic defects ≤ 7.0 cm² and lenticel ≤ 40%. Routed to Bin 2.
4.  **For Processing:** Exceeds Class II tolerances or contains critical defects (e.g., rot, fruit fly damage). Routed to Bin 3.

## 🏗️ Project Structure

*   **`revision/system_controller.py`**: The main entry point. Runs the YOLO inference loop, manages hardware control via multithreading, and hosts the Flask web server for the dashboard.
*   **`revision/vision_classifier2.py`**: Contains the core logic for translating YOLO segmentation outputs into real-world areas (using calibration data) and executing the classification rules.
*   **`revision/calibrate_camera.py`**: A utility script to measure a reference object on the conveyor belt and generate the `calibration.json` file (pixels to cm² mapping).
*   **`model/yoloV26s-segmentation.pt`**: The trained YOLO segmentation model weights.
*   **`revision/templates/` & `revision/static/`**: The HTML, CSS (glassmorphism UI), and JavaScript (SSE handling) for the web dashboard.

## 🚀 Getting Started

### Prerequisites

*   Python 3.8+
*   Required packages: `opencv-python`, `ultralytics`, `flask`, `numpy`
*   Hardware (optional): myCobot ultraArm, Conveyor Belt, and `pymycobot` package.

### 1. Calibration (Important)

Before running the system, you must calibrate the camera to ensure accurate defect measurement.
1. Place a reference square of known size on the conveyor belt.
2. Run the calibration script:
   ```bash
   python revision/calibrate_camera.py
   ```
3. Follow the on-screen instructions to draw a bounding box around the reference object. This will generate `revision/calibration.json`.

### 2. Running the System

Start the main controller. By default, it attempts to connect to the arm on `COM4` and the conveyor on `COM5`.

```bash
python revision/system_controller.py --camera 1 --arm_port COM4 --conveyor_port COM5
```

**To run in Simulation Mode (no hardware):**
```bash
python revision/system_controller.py --simulate
```

### 3. Monitoring

Once the system is running, open your web browser and navigate to:
**`http://localhost:5000`**

You will see the live camera feed, real-time classification logs, and counters for each mango class.

## 🛠️ Usage Controls

In the desktop OpenCV window:
*   **Click and Drag:** Draw a Focus Area (ROI) if you only want to scan a specific part of the camera feed.
*   **Press `q`:** Safely quit the application, stopping the conveyor and releasing the camera.
