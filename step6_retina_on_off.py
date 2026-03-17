# step6_retina_on_off.py — ON/OFF Retinal Spiking Filter 🔥
from brian2 import *
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage

print("\n🔥 Neuromorphic Retina (ON/OFF Cells) Running...\n")

# -------------------------------------------------------
# 1. LOAD IMAGE
# -------------------------------------------------------
img = Image.open("sample.jpg").convert("L")
img = img.resize((128, 128))
arr = np.array(img) / 255.0

# -------------------------------------------------------
# 2. CREATE ON/OFF CENTER SURROUND FILTERS (Difference of Gaussians)
# -------------------------------------------------------
def gaussian_kernel(size, sigma):
    ax = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / kernel.sum()

# Center-surround (Difference of Gaussians)
center = gaussian_kernel(35, 2)
surround = gaussian_kernel(35, 6)

DoG = center - surround  # ON-center receptive field
DoG_off = surround - center  # OFF-center receptive field

# -------------------------------------------------------
# 3. APPLY RETINAL FILTERS
# -------------------------------------------------------
on_map = ndimage.convolve(arr, DoG)
off_map = ndimage.convolve(arr, DoG_off)

# Normalize maps
on_map = (on_map - on_map.min()) / (on_map.max() - on_map.min())
off_map = (off_map - off_map.min()) / (off_map.max() - off_map.min())

# -------------------------------------------------------
# 4. CONVERT ON/OFF MAP → SPIKE RATES
# -------------------------------------------------------
max_rate = 200.0
rates_on  = on_map.flatten()  * max_rate
rates_off = off_map.flatten() * max_rate

N = rates_on.size
duration = 50*ms

# -------------------------------------------------------
# 5. RUN SNN FOR ON-CENTER RESPONSE
# -------------------------------------------------------
start_scope()

P_on = PoissonGroup(N, rates_on * Hz)
M_on = SpikeMonitor(P_on)

net = Network(collect())
net.run(duration)

spikes_on = np.array(M_on.count).reshape((128, 128))

# -------------------------------------------------------
# 6. RUN SNN FOR OFF-CENTER RESPONSE
# -------------------------------------------------------
start_scope()

P_off = PoissonGroup(N, rates_off * Hz)
M_off = SpikeMonitor(P_off)

net = Network(collect())
net.run(duration)

spikes_off = np.array(M_off.count).reshape((128, 128))

# -------------------------------------------------------
# 7. VISUALIZE RESULTS
# -------------------------------------------------------
plt.figure(figsize=(16, 8))

plt.subplot(2, 3, 1)
plt.title("Original")
plt.imshow(arr, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.title("ON-Center Filtered")
plt.imshow(on_map, cmap="inferno")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.title("OFF-Center Filtered")
plt.imshow(off_map, cmap="inferno")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.title("ON Spike Map")
plt.imshow(spikes_on, cmap="hot")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.title("OFF Spike Map")
plt.imshow(spikes_off, cmap="hot")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.title("ON - OFF Combined")
plt.imshow(spikes_on - spikes_off, cmap="bwr")
plt.axis("off")

plt.tight_layout()
plt.show()

print("\n🔥 Completed ON/OFF Retinal Neuromorphic Processing!\n")
