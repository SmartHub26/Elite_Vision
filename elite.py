"""
==========================================================
        REAL-TIME OBJECT DETECTION — YOLOv8
        Developer Edition (Polished & Optimized)
----------------------------------------------------------
    🎯 Goals:
       - High accuracy
       - Smooth FP
       - Clean UX
       - Professional structure
==========================================================
"""

import cv2
import time
from ultralytics import YOLO

# ── Load YOLO Model ──────────────────────────────────────
MODEL_PATH = "yolov8x.pt"  # Change to yolov8s.pt if laptop is slow
print(f"🚀 Loading model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# ── Initialize Webcam ─────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise Exception("❌ ERROR: Could not access the webcam!")

print("✅ Webcam initialized successfully.")
print("🎥 Starting live object detection... Press Q to exit.")
print("────────────────────────────────────────────────────────")

# ── Frame Loop ────────────────────────────────────────────
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame grab failed. Restarting camera...")
        continue

    # FPS calculation
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time else 0
    prev_time = current_time

    # Run YOLO model
    results = model.predict(frame, conf=0.35, verbose=False)

    # Draw detections on frame
    annotated_frame = results[0].plot()

    # Add polished UI
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_DUPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Total Objects: {len(results[0].boxes)}",
        (20, 80),
        cv2.FONT_HERSHEY_DUPLEX,
        0.9,
        (255, 0, 200),
        2
    )

    # Display Feed
    cv2.imshow("🔍 Elite Vision — YOLOv8 AI Detection", annotated_frame)

    # Quit key
    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
        print("\n👋 Exiting — Thanks for trying Elite Vision!")
        break

# ── Cleanup ──────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
