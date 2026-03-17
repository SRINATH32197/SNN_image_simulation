# step5_edge_detector.py — Neuromorphic Edge Detector 🔥
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
from brian2 import *

print("\n🔥 Neuromorphic Edge Detector Running...\n")

# -------------------------------------------------------
# 1. LOAD & PREPARE IMAGE
# -------------------------------------------------------
img = Image.open("sample.jpg").convert("L")  # grayscale
img = img.resize((128, 128))                 # smaller = faster
arr = np.array(img) / 255.0                  # normalize

# -------------------------------------------------------
# 2. SOBEL EDGE FILTER (Biological Retina Approx.)
# -------------------------------------------------------
sx = ndimage.sobel(arr, axis=0)   # vertical edges
sy = ndimage.sobel(arr, axis=1)   # horizontal edges
edge = np.hypot(sx, sy)           # combined magnitude
edge = edge / edge.max()          # normalize 0–1

# -------------------------------------------------------
# 3. CONVERT EDGE STRENGTH → SPIKE RATES
# -------------------------------------------------------
max_rate = 200.0       # strong edges → high firing
rates = edge.flatten() * max_rate

N = rates.shape[0]

# -------------------------------------------------------
# 4. BUILD SNN: Poisson Encoding + Spike Monitor
# -------------------------------------------------------
start_scope()
duration = 50*ms

# Input Poisson neurons
P = PoissonGroup(N, rates * Hz)

# Record spikes
M = SpikeMonitor(P)

# Run SNN
net = Network(collect())
net.run(duration)

# -------------------------------------------------------
# 5. BUILD SPIKE COUNT MAP (128×128)
# -------------------------------------------------------
counts = np.array(M.count).reshape((128, 128))

# -------------------------------------------------------
# 6. VISUALIZE RESULTS
# -------------------------------------------------------
plt.figure(figsize=(14, 6))

# Original
plt.subplot(1, 3, 1)
plt.title("Original Image")
plt.imshow(arr, cmap="gray")
plt.axis("off")

# Sobel Edge Map
plt.subplot(1, 3, 2)
plt.title("Sobel Edge Map")
plt.imshow(edge, cmap="inferno")
plt.axis("off")

# Spiking Edge Detection
plt.subplot(1, 3, 3)
plt.title("Neuromorphic Spike Map")
plt.imshow(counts, cmap="hot")
plt.axis("off")

plt.tight_layout()
plt.show()

print("\n🔥 Edge detection SNN completed successfully!\n")
