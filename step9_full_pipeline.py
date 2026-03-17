# step9_full_pipeline.py — Full Neuromorphic Vision Pipeline (FINAL FIXED)
# Combines: ON/OFF Retina (DoG), Sobel Edges, Edge Spikes,
# Temporal Motion, Motion Spikes, Direction Selective Neurons (DSGCs)

from brian2 import *
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage

# -------------------------
# CONFIG
# -------------------------
IMAGE_FILE = "sample.jpg"
IMG_SZ = (128, 128)
POISSON_MAX_RATE = 200.0

EDGE_DURATION = 50*ms
ONOFF_DURATION = 50*ms
MOTION_DURATION = 40*ms
DIRECTION_DURATION = 40*ms

# -------------------------
# UTILS
# -------------------------
def load_image(path, size=IMG_SZ):
    img = Image.open(path).convert("L")
    img = img.resize(size)
    arr = np.array(img) / 255.0
    return arr

def gaussian_kernel(size, sigma):
    ax = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    return kernel

def resize_kernel(kernel, target_size):
    """Resize Gaussian kernel to match center kernel size (no cv2)."""
    from scipy.ndimage import zoom
    factor = target_size / kernel.shape[0]
    resized = zoom(kernel, (factor, factor), order=1)
    resized /= resized.sum()
    return resized

def safe_normalize(x):
    mn, mx = x.min(), x.max()
    if mx - mn == 0:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)

def run_poisson_spike_map(rates, duration):
    start_scope()
    N = rates.size
    P = PoissonGroup(N, rates * Hz)
    M = SpikeMonitor(P)
    net = Network(collect())
    net.run(duration)
    return np.array(M.count).reshape(IMG_SZ)

# -------------------------
# 1) Load Image
# -------------------------
img = load_image(IMAGE_FILE)

# -------------------------
# 2) Sobel Edge Detection
# -------------------------
sx = ndimage.sobel(img, axis=0)
sy = ndimage.sobel(img, axis=1)
edge_mag = np.hypot(sx, sy)
edge_mag = safe_normalize(edge_mag)

edge_rates = edge_mag.flatten() * POISSON_MAX_RATE
edge_spike_map = run_poisson_spike_map(edge_rates, EDGE_DURATION)

# -------------------------
# 3) ON/OFF Retina (DoG Filters)
# -------------------------
center = gaussian_kernel(15, 2.0)
surround_big = gaussian_kernel(35, 6.0)
surround = resize_kernel(surround_big, 15)

DoG_on = center - surround
DoG_off = surround - center

on_map = ndimage.convolve(img, DoG_on, mode='reflect')
off_map = ndimage.convolve(img, DoG_off, mode='reflect')

on_map_n = safe_normalize(on_map)
off_map_n = safe_normalize(off_map)

spikes_on = run_poisson_spike_map(on_map_n.flatten() * POISSON_MAX_RATE, ONOFF_DURATION)
spikes_off = run_poisson_spike_map(off_map_n.flatten() * POISSON_MAX_RATE, ONOFF_DURATION)

# -------------------------
# 4) Temporal Motion
# -------------------------
shift_px = 5
frame1 = img
frame2 = np.roll(frame1, shift_px, axis=1)  # right shift = motion

motion_map = frame2 - frame1
motion_map_n = safe_normalize(motion_map)

motion_spikes = run_poisson_spike_map(
    motion_map_n.flatten() * POISSON_MAX_RATE,
    MOTION_DURATION
)

# -------------------------
# 5) Direction-selective Neurons (DSGC)
# -------------------------
frame_right = np.roll(frame1, shift_px, axis=1)
frame_left  = np.roll(frame1, -shift_px, axis=1)
frame_down  = np.roll(frame1, shift_px, axis=0)
frame_up    = np.roll(frame1, -shift_px, axis=0)

Rmap = safe_normalize(frame_right - frame1)
Lmap = safe_normalize(frame_left - frame1)
Dmap = safe_normalize(frame_down - frame1)
Umap = safe_normalize(frame_up - frame1)

spikes_R = run_poisson_spike_map(Rmap.flatten() * POISSON_MAX_RATE, DIRECTION_DURATION)
spikes_L = run_poisson_spike_map(Lmap.flatten() * POISSON_MAX_RATE, DIRECTION_DURATION)
spikes_D = run_poisson_spike_map(Dmap.flatten() * POISSON_MAX_RATE, DIRECTION_DURATION)
spikes_U = run_poisson_spike_map(Umap.flatten() * POISSON_MAX_RATE, DIRECTION_DURATION)

# -------------------------
# 6) Visualization
# -------------------------
plt.figure(figsize=(16, 12))

plt.subplot(4,4,1); plt.imshow(img, cmap='gray'); plt.title("Original"); plt.axis("off")
plt.subplot(4,4,2); plt.imshow(edge_mag, cmap='inferno'); plt.title("Sobel Edge"); plt.axis("off")
plt.subplot(4,4,3); plt.imshow(edge_spike_map, cmap='hot'); plt.title("Edge Spike Map"); plt.axis("off")

plt.subplot(4,4,4); plt.imshow(on_map_n, cmap='inferno'); plt.title("ON Map (DoG)"); plt.axis("off")
plt.subplot(4,4,5); plt.imshow(spikes_on, cmap='hot'); plt.title("ON Spike Map"); plt.axis("off")
plt.subplot(4,4,6); plt.imshow(off_map_n, cmap='inferno'); plt.title("OFF Map (DoG)"); plt.axis("off")
plt.subplot(4,4,7); plt.imshow(spikes_off, cmap='hot'); plt.title("OFF Spike Map"); plt.axis("off")

plt.subplot(4,4,8)
plt.imshow(spikes_on - spikes_off, cmap='bwr')
plt.title("ON - OFF Combined")
plt.axis("off")

plt.subplot(4,4,9); plt.imshow(frame1, cmap='gray'); plt.title("Frame1"); plt.axis("off")
plt.subplot(4,4,10); plt.imshow(frame2, cmap='gray'); plt.title("Frame2 (shift)"); plt.axis("off")
plt.subplot(4,4,11); plt.imshow(motion_map_n, cmap='inferno'); plt.title("Motion Map"); plt.axis("off")
plt.subplot(4,4,12); plt.imshow(motion_spikes, cmap='hot'); plt.title("Motion Spikes"); plt.axis("off")

plt.subplot(4,4,13); plt.imshow(Rmap, cmap='inferno'); plt.title("Right motion"); plt.axis("off")
plt.subplot(4,4,14); plt.imshow(spikes_R, cmap='hot'); plt.title("Right DSGC"); plt.axis("off")
plt.subplot(4,4,15); plt.imshow(Lmap, cmap='inferno'); plt.title("Left motion"); plt.axis("off")
plt.subplot(4,4,16); plt.imshow(spikes_L, cmap='hot'); plt.title("Left DSGC"); plt.axis("off")

plt.tight_layout()
plt.show()

# Second figure: Up/Down DSGC
plt.figure(figsize=(12,5))
plt.subplot(1,2,1); plt.imshow(Umap, cmap='inferno'); plt.title("Up motion"); plt.axis("off")
plt.subplot(1,2,2); plt.imshow(spikes_U, cmap='hot'); plt.title("Up DSGC"); plt.axis("off")
plt.tight_layout()
plt.show()

print("\n🔥 FULL NEUROMORPHIC VISION PIPELINE COMPLETED SUCCESSFULLY 🔥")
print("ON/OFF Retina | Sobel | Motion | Direction Selective SNNs\n")
