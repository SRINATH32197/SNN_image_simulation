# step2_inhibitory.py
from brian2 import *
import matplotlib.pyplot as plt
import numpy as np

start_scope()
duration = 400*ms
N = 40

frac_inh = 0.25
N_inh = int(N * frac_inh)
N_exc = N - N_inh

tau = 10*ms

# --------------------------------------------
# FIX: Correct Brian2 equation formatting
# --------------------------------------------
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''

G = NeuronGroup(N, eqs, threshold='v>1', reset='v=0', method='linear')

# Input drive
G.I[:N_exc] = '1.3 + 0.5*rand()'
G.I[N_exc:] = '0.9 + 0.4*rand()'

# Excitatory synapses
S_exc = Synapses(G[:N_exc], G,
                 '''
                 w : 1
                 ''',
                 on_pre='v_post += w')
S_exc.connect(p=0.15)
S_exc.w = '0.08*rand()'

# Inhibitory synapses
S_inh = Synapses(G[N_exc:], G,
                 '''
                 w : 1
                 ''',
                 on_pre='v_post -= w')  # inhibitory
S_inh.connect(p=0.25)
S_inh.w = '0.1 + 0.1*rand()'
S_inh.delay = '0.5*ms'

# Monitors
spikemon = SpikeMonitor(G)
statemon = StateMonitor(G, 'v', record=True)

run(duration)

# Plot raster
plt.figure(figsize=(10,3))
plt.scatter(spikemon.t/ms, spikemon.i, s=8)
plt.xlabel("Time (ms)")
plt.ylabel("Neuron index")
plt.title("Step2 - Inhibitory/Excitatory Network (E/I Balance)")
plt.grid(True)

# Plot voltages of first 6 neurons
plt.figure(figsize=(10,4))
for i in range(6):
    plt.plot(statemon.t/ms, statemon.v[i])
plt.xlabel("Time (ms)")
plt.ylabel("v")
plt.title("Membrane Potentials (Sample)")
plt.tight_layout()
plt.show()

print("Total spikes:", spikemon.num_spikes)
print("Exc:", N_exc, "| Inh:", N_inh)
