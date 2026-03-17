# step_conjugal_neuromorphic_simulation.py
# FULL CONJUGAL NEUROMORPHIC VISION SIMULATION
# Retina → ON/OFF → Edges → Motion → Direction Selectivity

from brian2 import *
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage

print("\n🧠🔥 Conjugal Neuromorphic Vision Simulation Running...\n")

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
IMAGE_FILE = "sample.jpg"   # ensure this exists
IMG_SIZE = (128, 128)
MAX_RATE = 200.0            # Hz
DURATION = 40 * ms
SHIFT = 5                   # pixels (motion)

# --------------------------------------------------
# UTILS
# --------------------------------------------------
def normalize(x):
    mn, mx = x.min(), x.max()
    if mx - mn == 0:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)

def run_spike_map(rate_map):
    start_scope()
    N = rate_map.size
    P = PoissonGroup(N, rate_map.flatten() * Hz)
    M = SpikeMonitor(P)
    net = Network(collect())
    net.run(DURATION)
    return np.array(M.count).reshape(IMG_SIZE)

def gaussian_kernel(size, sigma):
    ax = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return k / k.sum()

# --------------------------------------------------
# 1. LOAD IMAGE
# --------------------------------------------------
img = Image.open(IMAGE_FILE).convert("L").resize(IMG_SIZE)
img = np.array(img) / 255.0

# --------------------------------------------------
# 2. ON / OFF RETINA (Difference of Gaussians)
# --------------------------------------------------
center = gaussian_kernel(15, 2)
surround = gaussian_kernel(35, 6)
surround = ndimage.zoom(surround, 15/35)

DoG_on = center - surround
DoG_off = surround - center

on_map = normalize(ndimage.convolve(img, DoG_on))
off_map = normalize(ndimage.convolve(img, DoG_off))

on_spikes = run_spike_map(on_map * MAX_RATE)
off_spikes = run_spike_map(off_map * MAX_RATE)

# --------------------------------------------------
# 3. EDGE DETECTION (SOBEL)
# --------------------------------------------------
sx = ndimage.sobel(img, axis=0)
sy = ndimage.sobel(img, axis=1)
edge_map = normalize(np.hypot(sx, sy))
edge_spikes = run_spike_map(edge_map * MAX_RATE)

# --------------------------------------------------
# 4. TEMPORAL MOTION
# --------------------------------------------------
frame2 = np.roll(img, SHIFT, axis=1)   # right motion
motion_map = normalize(frame2 - img)
motion_spikes = run_spike_map(motion_map * MAX_RATE)

# --------------------------------------------------
# 5. DIRECTION SELECTIVE NEURONS (DSGC)
# --------------------------------------------------
right_map = normalize(np.roll(img, SHIFT, axis=1) - img)
left_map  = normalize(np.roll(img, -SHIFT, axis=1) - img)
up_map    = normalize(np.roll(img, -SHIFT, axis=0) - img)
down_map  = normalize(np.roll(img, SHIFT, axis=0) - img)

spikes_R = run_spike_map(right_map * MAX_RATE)
spikes_L = run_spike_map(left_map * MAX_RATE)
spikes_U = run_spike_map(up_map * MAX_RATE)
spikes_D = run_spike_map(down_map * MAX_RATE)

# --------------------------------------------------
# 6. VISUALIZATION (CONJUGAL OUTPUT)
# --------------------------------------------------
plt.figure(figsize=(16, 12))

plt.subplot(4,4,1); plt.imshow(img, cmap='gray'); plt.title("Original"); plt.axis('off')
plt.subplot(4,4,2); plt.imshow(on_map, cmap='inferno'); plt.title("ON Retina"); plt.axis('off')
plt.subplot(4,4,3); plt.imshow(off_map, cmap='inferno'); plt.title("OFF Retina"); plt.axis('off')
plt.subplot(4,4,4); plt.imshow(on_spikes - off_spikes, cmap='bwr'); plt.title("ON-OFF Spikes"); plt.axis('off')

plt.subplot(4,4,5); plt.imshow(edge_map, cmap='inferno'); plt.title("Edge Map"); plt.axis('off')
plt.subplot(4,4,6); plt.imshow(edge_spikes, cmap='hot'); plt.title("Edge Spikes"); plt.axis('off')
plt.subplot(4,4,7); plt.imshow(motion_map, cmap='inferno'); plt.title("Motion Map"); plt.axis('off')
plt.subplot(4,4,8); plt.imshow(motion_spikes, cmap='hot'); plt.title("Motion Spikes"); plt.axis('off')

plt.subplot(4,4,9); plt.imshow(right_map, cmap='inferno'); plt.title("Right Motion"); plt.axis('off')
plt.subplot(4,4,10); plt.imshow(spikes_R, cmap='hot'); plt.title("Right DSGC"); plt.axis('off')
plt.subplot(4,4,11); plt.imshow(left_map, cmap='inferno'); plt.title("Left Motion"); plt.axis('off')
plt.subplot(4,4,12); plt.imshow(spikes_L, cmap='hot'); plt.title("Left DSGC"); plt.axis('off')

plt.subplot(4,4,13); plt.imshow(up_map, cmap='inferno'); plt.title("Up Motion"); plt.axis('off')
plt.subplot(4,4,14); plt.imshow(spikes_U, cmap='hot'); plt.title("Up DSGC"); plt.axis('off')
plt.subplot(4,4,15); plt.imshow(down_map, cmap='inferno'); plt.title("Down Motion"); plt.axis('off')
plt.subplot(4,4,16); plt.imshow(spikes_D, cmap='hot'); plt.title("Down DSGC"); plt.axis('off')

plt.tight_layout()
plt.show()

print("\n✅ Conjugal Neuromorphic Vision Simulation Completed Successfully!")
