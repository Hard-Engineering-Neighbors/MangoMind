"""
Camera calibration for the mango scanner.

Why this exists: PIXELS_PER_CM2 in vision_classifier.py cannot be guessed
correctly from first principles without knowing the camera's exact focal
length and sensor size - and even then, small mounting-angle differences
throw it off. The reliable way to get this number is to measure it directly
with the camera mounted exactly as it will be in production (11 inches above
the conveyor belt) and a reference object of known size in frame.

HOW TO USE:
1. Print or cut a flat square of known size (a 5cm x 5cm square works well -
   an index card or a piece of cardstock is fine). Matte, non-glossy material
   photographs more cleanly than glossy paper.
2. Place it flat on the conveyor belt, centered under the camera, at the same
   11" height the camera will run at in production.
3. Run this script with the same --camera index vision_classifier.py uses.
4. Click the FOUR corners of the square, in any order. Press 'r' to redo,
   'q' to cancel.
5. The script computes pixels_per_cm2 and writes calibration.json next to
   this file. vision_classifier.py picks it up automatically.

Re-run this any time the camera, lens, or mounting height changes.
"""

import cv2
import numpy as np
import json
import argparse
from pathlib import Path

CALIBRATION_PATH = Path(__file__).parent / "calibration.json"

clicked_points = []


def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicked_points) < 4:
        clicked_points.append((x, y))


def polygon_area(points):
    """Shoelace formula - works for the general quadrilateral a hand-clicked
    square will actually form (rarely a perfect axis-aligned square)."""
    pts = np.array(points, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def main():
    parser = argparse.ArgumentParser(description="Calibrate pixels-per-cm^2 for the mango scanner")
    parser.add_argument("--camera", type=int, default=1, help="Camera index (match vision_classifier.py)")
    parser.add_argument("--height-in", type=float, default=11.0, help="Camera height above conveyor, inches")
    parser.add_argument("--ref-size-cm", type=float, default=5.0, help="Side length of the reference square, cm")
    args = parser.parse_args()

    ref_area_cm2 = args.ref_size_cm ** 2

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Error: Could not open the camera.")
        return

    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", mouse_callback)

    print(f"Reference square: {args.ref_size_cm}cm x {args.ref_size_cm}cm "
          f"({ref_area_cm2:.1f} cm^2) at {args.height_in}in camera height.")
    print("Click its 4 corners in the live feed. 'r' = redo, 'q' = cancel.\n")

    global clicked_points
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        display = frame.copy()
        for pt in clicked_points:
            cv2.circle(display, pt, 6, (0, 0, 255), -1)
        if len(clicked_points) >= 2:
            cv2.polylines(display, [np.array(clicked_points)], len(clicked_points) == 4, (0, 255, 0), 2)

        cv2.putText(display, f"Corners: {len(clicked_points)}/4  (r=redo, q=cancel)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Calibration", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            clicked_points = []
        elif key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            return

        if len(clicked_points) == 4:
            cv2.imshow("Calibration", display)
            cv2.waitKey(500)
            break

    cap.release()
    cv2.destroyAllWindows()

    pixel_area = polygon_area(clicked_points)
    pixels_per_cm2 = pixel_area / ref_area_cm2

    print(f"\nMeasured pixel area of reference square: {pixel_area:.1f} px^2")
    print(f"Reference physical area                : {ref_area_cm2:.1f} cm^2")
    print(f"=> pixels_per_cm2 = {pixels_per_cm2:.3f}")

    calibration = {
        "pixels_per_cm2": pixels_per_cm2,
        "camera_height_in": args.height_in,
        "reference_square_cm": args.ref_size_cm,
    }
    CALIBRATION_PATH.write_text(json.dumps(calibration, indent=2))
    print(f"\nWritten to {CALIBRATION_PATH.resolve()}")
    print("vision_classifier.py will pick this up automatically next run.")


if __name__ == "__main__":
    main()
