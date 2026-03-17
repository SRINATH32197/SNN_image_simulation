# step12_webcam_neuromorphic.py
# Real-time neuromorphic vision using webcam

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

print("\n📸 Neuromorphic Webcam Vision Started (press Q to quit)\n")

cap = cv2.VideoCapture(0)

prev_frame = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128))
    gray = gray / 255.0

    # Edge detection
    sx = ndimage.sobel(gray, axis=0)
    sy = ndimage.sobel(gray, axis=1)
    edges = np.hypot(sx, sy)
    edges /= edges.max() if edges.max() != 0 else 1

    # Motion detection
    if prev_frame is None:
        prev_frame = gray
        continue

    motion = gray - prev_frame
    motion = (motion - motion.min()) / (motion.max() - motion.min() + 1e-6)

    # Display
    cv2.imshow("Original", gray)
    cv2.imshow("Edges (Neuromorphic)", edges)
    cv2.imshow("Motion (Neuromorphic)", motion)

    prev_frame = gray

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\n✅ Webcam neuromorphic vision stopped.")
