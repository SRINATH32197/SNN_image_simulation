# step8_direction_selective.py — Direction-Selective Neurons (DSGCs) 🔥
from brian2 import *
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

print("\n🔥 Direction-Selective Motion Neurons (DSGCs) Running...\n")

# -------------------------------------------------------
# 1. LOAD IMAGE (Frame 1)
# -------------------------------------------------------
img = Image.open("sample.jpg").convert("L")
img = img.resize((128, 128))
frame1 = np.array(img) / 255.0

# -------------------------------------------------------
# 2. CREATE FRAME 2 (Simulate Motion)
# -------------------------------------------------------
shift = 5  # pixels

frame_right  = np.roll(frame1, shift, axis=1)   # motion → right
frame_left   = np.roll(frame1, -shift, axis=1)  # motion → left
frame_down   = np.roll(frame1, shift, axis=0)   # motion ↓
frame_up     = np.roll(frame1, -shift, axis=0)  # motion ↑

# -------------------------------------------------------
# 3. COMPUTE DIRECTION-SELECTIVE MOTION MAPS
# -------------------------------------------------------
motion_right = (frame_right - frame1)
motion_left  = (frame_left  - frame1)
motion_down  = (frame_down  - frame1)
motion_up    = (frame_up    - frame1)

# Normalize each
def norm(x):
    return (x - x.min()) / (x.max() - x.min())

Rmap = norm(motion_right)
Lmap = norm(motion_left)
Dmap = norm(motion_down)
Umap = norm(motion_up)

# -------------------------------------------------------
# 4. CONVERT EACH MAP INTO SPIKE RATES
# -------------------------------------------------------
max_rate = 200.0
rates_R = Rmap.flatten() * max_rate
rates_L = Lmap.flatten() * max_rate
rates_D = Dmap.flatten() * max_rate
rates_U = Umap.flatten() * max_rate

N = rates_R.size
duration = 50*ms

def run_snn(rates):
    start_scope()
    P = PoissonGroup(N, rates * Hz)
    M = SpikeMonitor(P)
    net = Network(collect())
    net.run(duration)
    return np.array(M.count).reshape((128, 128))

# -------------------------------------------------------
# 5. RUN SNN FOR ALL 4 DIRECTIONS
# -------------------------------------------------------
spikes_R = run_snn(rates_R)   # Rightward motion
spikes_L = run_snn(rates_L)   # Leftward motion
spikes_D = run_snn(rates_D)   # Downward motion
spikes_U = run_snn(rates_U)   # Upward motion

# -------------------------------------------------------
# 6. VISUALIZE RESULTS
# -------------------------------------------------------
plt.figure(figsize=(16, 10))

plt.subplot(3, 3, 1)
plt.title("Frame 1 (Original)")
plt.imshow(frame1, cmap="gray")
plt.axis("off")

plt.subplot(3, 3, 2)
plt.title("Rightward Motion Map")
plt.imshow(Rmap, cmap="inferno")
plt.axis("off")

plt.subplot(3, 3, 3)
plt.title("Leftward Motion Map")
plt.imshow(Lmap, cmap="inferno")
plt.axis("off")

plt.subplot(3, 3, 4)
plt.title("Upward Motion Map")
plt.imshow(Umap, cmap="inferno")
plt.axis("off")

plt.subplot(3, 3, 5)
plt.title("Downward Motion Map")
plt.imshow(Dmap, cmap="inferno")
plt.axis("off")

plt.subplot(3, 3, 6)
plt.title("DSGC Rightward Spikes")
plt.imshow(spikes_R, cmap="hot")
plt.axis("off")

plt.subplot(3, 3, 7)
plt.title("DSGC Leftward Spikes")
plt.imshow(spikes_L, cmap="hot")
plt.axis("off")

plt.subplot(3, 3, 8)
plt.title("DSGC Upward Spikes")
plt.imshow(spikes_U, cmap="hot")
plt.axis("off")

plt.subplot(3, 3, 9)
plt.title("DSGC Downward Spikes")
plt.imshow(spikes_D, cmap="hot")
plt.axis("off")

plt.tight_layout()
plt.show()

print("\n🔥 Direction-Selective Motion Detection Completed Successfully!\n")
