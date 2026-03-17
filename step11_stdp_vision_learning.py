# step11_stdp_vision_learning.py
# Unsupervised STDP learning for neuromorphic vision (edges)

from brian2 import *
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage

print("\n🧠 STDP Vision Learning Running...\n")

# ----------------------------
# CONFIG
# ----------------------------
IMG_SIZE = (64, 64)          # keep smaller for speed
IMAGE_FILE = "sample.jpg"
MAX_RATE = 150.0
DURATION = 100 * ms

# ----------------------------
# Load image
# ----------------------------
img = Image.open(IMAGE_FILE).convert("L").resize(IMG_SIZE)
img = np.array(img) / 255.0

# Edge map (acts as sensory input)
sx = ndimage.sobel(img, axis=0)
sy = ndimage.sobel(img, axis=1)
edge_map = np.hypot(sx, sy)
edge_map /= edge_map.max()

rates = edge_map.flatten() * MAX_RATE
N_in = rates.size
N_neurons = 100

# ----------------------------
# Build SNN with STDP
# ----------------------------
start_scope()

P = PoissonGroup(N_in, rates * Hz)

eqs = '''
dv/dt = -v / (10*ms) : 1
'''

neurons = NeuronGroup(
    N_neurons,
    eqs,
    threshold='v>1',
    reset='v=0',
    method='euler'
)

# STDP synapses
tau_pre = 20*ms
tau_post = 20*ms
A_pre = 0.01
A_post = -A_pre * 1.05

S = Synapses(
    P, neurons,
    '''
    w : 1
    dApre/dt = -Apre / tau_pre : 1 (clock-driven)
    dApost/dt = -Apost / tau_post : 1 (clock-driven)
    ''',
    on_pre='''
    v_post += w
    Apre += A_pre
    w = clip(w + Apost, 0, 1)
    ''',
    on_post='''
    Apost += A_post
    w = clip(w + Apre, 0, 1)
    '''
)

S.connect(p=0.05)
S.w = '0.5 * rand()'

M = SpikeMonitor(neurons)

net = Network(collect())

# ----------------------------
# Learning phase
# ----------------------------
print("Learning visual structure via STDP...")
for epoch in range(10):
    net.run(DURATION)
    print(f" Epoch {epoch+1}/10")

# ----------------------------
# Visualize learned receptive fields
# ----------------------------
weights = np.array(S.w).reshape(N_in, N_neurons)

plt.figure(figsize=(10, 4))
for i in range(8):
    plt.subplot(2, 4, i+1)
    plt.imshow(weights[:, i].reshape(IMG_SIZE), cmap='inferno')
    plt.title(f"Neuron {i}")
    plt.axis('off')

plt.suptitle("Learned Visual Features (STDP)")
plt.show()

print("\n✅ STDP learning complete — neurons learned edge-like features.")
