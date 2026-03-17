# neuromorphic_snn_realtime_system.py
# FULL NEUROMORPHIC SNN PIPELINE (STEP 1 → STEP 12 COMBINED)
# Retina → ON/OFF → Edge → Motion → Direction → STDP → Real-time Webcam

from brian2 import *
import numpy as np
import cv2
from scipy import ndimage
import matplotlib.pyplot as plt

print("\n🧠🔥 FULL NEUROMORPHIC SNN SYSTEM STARTED\n")

# ================================
# CONFIG
# ================================
IMG_SIZE = 64
MAX_RATE = 200.0
SHIFT = 3
DURATION = 30 * ms

# ================================
# UTILS
# ================================
def normalize(x):
    mn, mx = x.min(), x.max()
    return np.zeros_like(x) if mx - mn == 0 else (x - mn) / (mx - mn)

def gaussian(size, sigma):
    ax = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(ax, ax)
    g = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return g / g.sum()

def run_spike_map(rate_map):
    start_scope()
    P = PoissonGroup(rate_map.size, rate_map.flatten() * Hz)
    M = SpikeMonitor(P)
    net = Network(collect())
    net.run(DURATION)
    return np.array(M.count).reshape((IMG_SIZE, IMG_SIZE))

# ================================
# STDP NETWORK (LEARNING CORE)
# ================================
N_INPUT = IMG_SIZE * IMG_SIZE
N_NEURONS = 100

start_scope()

P_learn = PoissonGroup(N_INPUT, rates=0*Hz)

eqs = '''
dv/dt = -v / (10*ms) : 1
'''

neurons = NeuronGroup(N_NEURONS, eqs, threshold='v>1', reset='v=0', method='euler')

S = Synapses(
    P_learn, neurons,
    '''
    w : 1
    dApre/dt = -Apre / (20*ms) : 1 (clock-driven)
    dApost/dt = -Apost / (20*ms) : 1 (clock-driven)
    ''',
    on_pre='''
    v_post += w
    Apre += 0.01
    w = clip(w + Apost, 0, 1)
    ''',
    on_post='''
    Apost -= 0.012
    w = clip(w + Apre, 0, 1)
    '''
)

S.connect(p=0.03)
S.w = '0.5*rand()'

net_learn = Network(collect())

# ================================
# RETINA FILTERS
# ================================
center = gaussian(9, 1.5)
surround = gaussian(21, 5.0)
surround = ndimage.zoom(surround, 9/21)

DoG_on = center - surround
DoG_off = surround - center

# ================================
# REAL-TIME OPENCV LOOP
# ================================
cap = cv2.VideoCapture(0)
prev = None

print("📸 Webcam running — press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    gray = gray / 255.0

    # ----------------
    # ON / OFF Retina
    # ----------------
    on_map = normalize(ndimage.convolve(gray, DoG_on))
    off_map = normalize(ndimage.convolve(gray, DoG_off))
    retina = normalize(on_map - off_map)

    # ----------------
    # Edge Detection
    # ----------------
    sx = ndimage.sobel(gray, axis=0)
    sy = ndimage.sobel(gray, axis=1)
    edges = normalize(np.hypot(sx, sy))

    # ----------------
    # Motion Detection
    # ----------------
    if prev is None:
        prev = gray
        continue

    motion = normalize(gray - prev)
    prev = gray

    # ----------------
    # Direction Selective Maps
    # ----------------
    right = normalize(np.roll(gray, SHIFT, axis=1) - gray)
    left  = normalize(np.roll(gray, -SHIFT, axis=1) - gray)
    up    = normalize(np.roll(gray, -SHIFT, axis=0) - gray)
    down  = normalize(np.roll(gray, SHIFT, axis=0) - gray)

    # ----------------
    # Combine for Learning
    # ----------------
    combined = normalize(retina + edges + motion)

    # ----------------
    # STDP Learning Step
    # ----------------
    P_learn.rates = combined.flatten() * MAX_RATE * Hz
    neurons.v = 0
    net_learn.run(DURATION)

    # ----------------
    # DISPLAY
    # ----------------
    cv2.imshow("Original", gray)
    cv2.imshow("Retina ON-OFF", retina)
    cv2.imshow("Edges", edges)
    cv2.imshow("Motion", motion)
    cv2.imshow("Right DSGC", right)
    cv2.imshow("Left DSGC", left)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\n✅ FULL NEUROMORPHIC SNN SYSTEM STOPPED\n")
