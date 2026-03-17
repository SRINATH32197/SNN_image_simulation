# step1_synaptic.py
from brian2 import *
import matplotlib.pyplot as plt
import numpy as np

start_scope()
duration = 300*ms
N = 16

# LIF model
tau = 10*ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''

G = NeuronGroup(N, eqs, threshold='v>1', reset='v=0', method='linear')
G.I = '1.2 + 0.6*rand()'   # strong enough to ensure firing

# ------------------------------------
# FIXED SYNAPSE MODEL (add w : 1)
# ------------------------------------
S = Synapses(G, G,
             '''
             w : 1   # synaptic weight variable
             ''',
             on_pre='v_post += w')

S.connect(condition='i != j', p=0.25)
S.w = '0.12 * rand()'
S.delay = '0.5*ms + rand()*ms'

# monitors
spikemon = SpikeMonitor(G)
statemon = StateMonitor(G, 'v', record=True)

run(duration)

# raster
plt.figure(figsize=(8,3))
plt.scatter(spikemon.t/ms, spikemon.i, s=10)
plt.xlabel('Time (ms)')
plt.ylabel('Neuron index')
plt.title('Step1 - Spike raster (excitatory)')
plt.grid(True)

# voltages
plt.figure(figsize=(8,4))
for i in range(min(6, N)):
    plt.plot(statemon.t/ms, statemon.v[i])
plt.xlabel("Time (ms)")
plt.ylabel("v")
plt.title("Membrane potentials - sample neurons")
plt.tight_layout()
plt.show()

print("Total spikes:", spikemon.num_spikes)
