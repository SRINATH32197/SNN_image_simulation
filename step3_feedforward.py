from brian2 import *
import matplotlib.pyplot as plt
import numpy as np

start_scope()
duration = 300*ms

# layer sizes
N_in = 100
N_hidden = 40
N_out = 10

# INPUT LAYER (much higher rate for testing)
rates = '120*Hz * (0.5 + 0.5*rand())'
P = PoissonGroup(N_in, rates)

# LIF model with input current term
tau = 10*ms
eqs = '''
dv/dt = (-v + I)/tau : 1
I : 1
'''

hidden = NeuronGroup(N_hidden, eqs, threshold='v>1', reset='v=0', method='linear')
output = NeuronGroup(N_out, eqs, threshold='v>1', reset='v=0', method='linear')

# Give hidden & output small baseline current
hidden.I = 0.2
output.I = 0.2

# -----------------------------
# Synapses with stronger weights
# -----------------------------

# Input → Hidden
S_in_hidden = Synapses(P, hidden,
                       '''
                       w : 1
                       ''',
                       on_pre='v_post += w')
S_in_hidden.connect(p=0.25)
S_in_hidden.w = '0.2 + 0.1*rand()'   # MUCH STRONGER

# Hidden → Output
S_hidden_out = Synapses(hidden, output,
                        '''
                        w : 1
                        ''',
                        on_pre='v_post += w')
S_hidden_out.connect(p=0.3)
S_hidden_out.w = '0.25*rand()'       # stronger

# Monitors
spikemon_in = SpikeMonitor(P)
spikemon_h = SpikeMonitor(hidden)
spikemon_out = SpikeMonitor(output)

run(duration)

# PLOTS
plt.figure(figsize=(12,4))

plt.subplot(131)
plt.scatter(spikemon_in.t/ms, spikemon_in.i, s=2)
plt.title("Input Layer")

plt.subplot(132)
plt.scatter(spikemon_h.t/ms, spikemon_h.i, s=4)
plt.title("Hidden Layer")

plt.subplot(133)
plt.scatter(spikemon_out.t/ms, spikemon_out.i, s=8)
plt.title("Output Layer")

plt.tight_layout()
plt.show()

print("Input spikes:", spikemon_in.num_spikes)
print("Hidden spikes:", spikemon_h.num_spikes)
print("Output spikes:", spikemon_out.num_spikes)
