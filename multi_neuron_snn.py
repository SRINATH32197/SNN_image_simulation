from brian2 import *
import matplotlib.pyplot as plt

# Simulation settings
start_scope()
duration = 200*ms

# Number of neurons
N = 10

# LIF neuron model
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1  # input current
'''

# Create group of neurons
G = NeuronGroup(N, eqs, threshold='v>1', reset='v=0', method='linear')

# Random input current to each neuron
# Stronger input currents to ensure spiking
G.I = '1.3 + 0.7*rand()'    # each neuron gets slightly different input

# Record spikes + voltage
spikemon = SpikeMonitor(G)
statemon = StateMonitor(G, 'v', record=True)

# Run the simulation
run(duration)

# Plot raster plot (spike visualization)
plt.figure(figsize=(10, 4))
plt.scatter(spikemon.t/ms, spikemon.i, s=12, color='black')
plt.title("Spike Raster Plot - Multi Neuron SNN")
plt.xlabel('Time (ms)')
plt.ylabel('Neuron index')
plt.grid(True)

# Plot membrane potentials
plt.figure(figsize=(10, 5))
for i in range(N):
    plt.plot(statemon.t/ms, statemon.v[i], label=f'Neuron {i}')
plt.title("Membrane Potentials of Neurons")
plt.xlabel("Time (ms)")
plt.ylabel("Voltage (v)")
plt.grid(True)

plt.tight_layout()
plt.show()

print("Total spikes fired:", spikemon.num_spikes)
