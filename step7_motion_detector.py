# step7_motion_detector.py — Neuromorphic Motion Detection 🔥
from brian2 import *
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2

print("\n🔥 Neuromorphic Motion Detector Running...\n")

# -------------------------------------------------------
# 1. LOAD IMAGE SEQUENCE (we simulate motion manually)
# -------------------------------------------------------
img = Image.open("sample.jpg").convert("L")
img = img.resize((128, 128))
frame1 = np.array(img) / 255.0

# Create a second frame: SHIFT image to the right (simulated motion)
frame2 = np.roll(frame1, shift=5, axis=1)  # 5-pixel motion

# -------------------------------------------------------
# 2. TEMPORAL DIFFERENCE (Motion Energy)
# -------------------------------------------------------
motion_map = frame2 - frame1

# Normalize
motion_norm = (motion_map - motion_map.min()) / (motion_map.max() - motion_map.min())

# -------------------------------------------------------
# 3. SPIKE RATES FOR MOTION RESPONSE
# -------------------------------------------------------
max_rate = 200.0
rates = motion_norm.flatten() * max_rate  # Hz

N = rates.size
duration = 40*ms

# -------------------------------------------------------
# 4. RUN TEMPORAL MOTION SNN
# -------------------------------------------------------
start_scope()

P = PoissonGroup(N, rates * Hz)
M = SpikeMonitor(P)

net = Network(collect())
net.run(duration)

motion_spikes = np.array(M.count).reshape((128, 128))

# -------------------------------------------------------
# 5. VISUALIZE RESULTS
# -------------------------------------------------------
plt.figure(figsize=(14, 8))

plt.subplot(2, 3, 1)
plt.title("Frame 1")
plt.imshow(frame1, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.title("Frame 2 (Shifted)")
plt.imshow(frame2, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.title("Temporal Difference (Motion)")
plt.imshow(motion_norm, cmap="inferno")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.title("Motion Spike Map")
plt.imshow(motion_spikes, cmap="hot")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.title("ON Motion (Positive)")
plt.imshow(np.clip(motion_spikes, 0, None), cmap="hot")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.title("OFF Motion (Negative)")
plt.imshow(np.clip(-motion_spikes, 0, None), cmap="hot")
plt.axis("off")

plt.tight_layout()
plt.show()

print("\n🔥 Motion detection completed successfully!\n")
