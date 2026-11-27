"""
Phase 1: Real-time object detection from webcam
Libraries: OpenCV (camera + drawing) + Ultralytics YOLOv8 (pretrained detector)
Press 'q' to quit.
"""

import sys
import subprocess


def ensure(package, import_name=None):
    try:
        __import__(import_name or package)
    except ImportError:
        print(f"Installing {package} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])


ensure("opencv-python", "cv2")
ensure("ultralytics")

import cv2
from ultralytics import YOLO

# ---------------- Settings ----------------
CAMERA_INDEX = 0          # 0 = default webcam, try 1 if it doesn't open
CONF_THRESHOLD = 0.5      # minimum confidence (0-1) to show a detection
MODEL_NAME = "yolov8n.pt" # downloads automatically on first run

# Friendlier names for some COCO labels
RENAME = {
    "cell phone": "phone",
    "tv": "monitor/TV",
    "remote": "remote control",
}


def main():
    model = YOLO(MODEL_NAME)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    print("Webcam started. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Error: failed to read frame.")
            break

        # Run detection on the current frame
        results = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]

        # Draw each detection
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            name = model.names[int(box.cls[0])]
            name = RENAME.get(name, name)

            label = f"{name} {conf:.0%}"

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Label with background so it's readable
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            top = max(y1 - th - baseline - 4, 0)
            cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + baseline + 4),
                          (0, 255, 0), -1)
            cv2.putText(frame, label, (x1 + 3, top + th + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.imshow("Object Detection - Phase 1 (press q to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()