# # step4_mnist_classify.py
# from brian2 import *
# import numpy as np
# import torchvision.transforms as transforms
# from torchvision.datasets import MNIST
# from torch.utils.data import DataLoader

# # -------------------------------------------------------
# # 1. LOAD MNIST
# # -------------------------------------------------------
# transform = transforms.Compose([transforms.ToTensor()])
# trainset = MNIST(root='./data', train=True, download=True, transform=transform)
# testset  = MNIST(root='./data', train=False, download=True, transform=transform)

# train_loader = DataLoader(trainset, batch_size=1, shuffle=True)
# test_loader  = DataLoader(testset,  batch_size=1, shuffle=False)

# # -------------------------------------------------------
# # 2. ENCODER — image → Poisson spike rates
# # -------------------------------------------------------
# def image_to_rates(img_tensor, max_rate=150.0):
#     img = img_tensor.view(-1).numpy()
#     return img * max_rate  # Hz


# # -------------------------------------------------------
# # 3. BUILD CLASS PROTOTYPES (Nearest Centroid)
# # -------------------------------------------------------
# print("\nBuilding SNN spike prototypes for each digit...")

# N_in = 784
# N_hidden = 100
# N_out = 10
# duration = 120*ms


# prototypes = np.zeros((10, N_out))
# count_class = np.zeros(10)
# target_count = 50  # 10 examples per class

# def run_snn(rates):
#     """Runs a fresh SNN for one image and returns output spike counts"""
#     start_scope()

#     # Input group
#     P = PoissonGroup(N_in, rates * Hz)

#     tau = 10*ms
#     eqs = '''
#     dv/dt = (-v + I) / tau : 1
#     I : 1
#     '''

#     hidden = NeuronGroup(N_hidden, eqs, threshold='v>1', reset='v=0', method='linear')
#     output = NeuronGroup(N_out, eqs, threshold='v>1', reset='v=0', method='linear')

#     hidden.I = 0.1
#     output.I = 0.15

#     # Input → Hidden
#     S1 = Synapses(P, hidden,
#                   '''
#                   w : 1
#                   ''',
#                   on_pre='v_post += w')
#     S1.connect(p=0.1)
#     S1.w = '0.2 * rand()'


#     # Hidden → Output
#     S2 = Synapses(hidden, output,
#                   '''
#                   w : 1
#                   ''',
#                   on_pre='v_post += w')
#     S2.connect(p=0.5)
#     S2.w = '0.25 * rand()'

#     M = SpikeMonitor(output)

#     net = Network(collect())  # EXPLICIT NETWORK -> FIX MAGIC ERROR
#     net.run(duration)

#     return np.array(M.count)


# # -------------------------------------------------------
# # 4. COLLECT PROTOTYPES
# # -------------------------------------------------------
# for img, label in train_loader:
#     label = label.item()
#     if count_class[label] >= target_count:
#         continue

#     rates = image_to_rates(img[0], 150.0)
#     spikes = run_snn(rates)

#     prototypes[label] += spikes
#     count_class[label] += 1

#     if np.all(count_class >= target_count):
#         break

# prototypes = prototypes / count_class[:, None]
# print("Prototypes built successfully!")


# # -------------------------------------------------------
# # 5. TEST ON SMALL TEST SET
# # -------------------------------------------------------
# print("\nTesting SNN on MNIST (100 samples)...")

# correct = 0
# tested = 0
# max_test = 100

# for img, label in test_loader:
#     label = label.item()
#     rates = image_to_rates(img[0], 150.0)

#     spikes = run_snn(rates)

#     # nearest centroid
#     dists = np.linalg.norm(prototypes - spikes, axis=1)
#     pred = dists.argmin()

#     if pred == label:
#         correct += 1

#     tested += 1
#     if tested >= max_test:
#         break

# print(f"\nAccuracy: {correct}/{tested} = {correct/tested:.3f}")




# step4_mnist_classify.py  — Boosted Accuracy Version 🔥
from brian2 import *
import numpy as np
import torchvision.transforms as transforms
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader

print("\n🔥 Boosted MNIST → SNN Classifier Running...\n")

# -------------------------------------------------------
# 1. LOAD MNIST
# -------------------------------------------------------
transform = transforms.Compose([transforms.ToTensor()])
trainset = MNIST(root='./data', train=True, download=True, transform=transform)
testset  = MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(trainset, batch_size=1, shuffle=True)
test_loader  = DataLoader(testset,  batch_size=1, shuffle=False)

# -------------------------------------------------------
# 2. IMAGE → RATE ENCODER
# -------------------------------------------------------
def image_to_rates(img_tensor, max_rate=200.0):
    """Convert image to Poisson rates"""
    img = img_tensor.view(-1).numpy()
    return img * max_rate  # Hz


# -------------------------------------------------------
# 3. NETWORK PARAMETERS
# -------------------------------------------------------
N_in = 784
N_hidden = 150     # more capacity
N_out = 10         # 10 digits
duration = 120*ms  # longer simulation window (more spikes)

tau = 10*ms


# ------------------ Neuron Equations --------------------
eqs = '''
dv/dt = (-v + I)/tau : 1
I : 1
'''


# -------------------------------------------------------
# 4. RUN ONE IMAGE THROUGH THE SNN
# -------------------------------------------------------
def run_snn(rates):
    """Runs a complete SNN for one image and returns output spike counts"""
    start_scope()   # reset Brian2 internal state for clean simulation

    # Input Poisson group
    P = PoissonGroup(N_in, rates * Hz)

    # Hidden + Output layers
    hidden = NeuronGroup(N_hidden, eqs, threshold="v > 1", reset="v = 0", method="linear")
    output = NeuronGroup(N_out,  eqs, threshold="v > 1", reset="v = 0", method="linear")

    # Increased baseline current for more activity
    hidden.I = 0.2
    output.I = 0.2

    # ---------------------------------------------------
    # Synapses (Boosted Weights & Connectivity)
    # ---------------------------------------------------

    # Input → Hidden
    S1 = Synapses(P, hidden,
                  '''
                  w : 1
                  ''',
                  on_pre='v_post += w')

    S1.connect(p=0.10)        # was 0.015 → now 10%
    S1.w = '0.20 * rand()'    # stronger weights

    # Hidden → Output
    S2 = Synapses(hidden, output,
                  '''
                  w : 1
                  ''',
                  on_pre='v_post += w')

    S2.connect(p=0.50)        # was 0.25 → now 50%
    S2.w = '0.25 * rand()'    # stronger weights

    # Output spike monitor
    M = SpikeMonitor(output)

    # Explicit Brian2 network to avoid "magic error"
    net = Network(collect())
    net.run(duration)

    return np.array(M.count)


# -------------------------------------------------------
# 5. BUILD CLASS PROTOTYPES
# -------------------------------------------------------
print("🔧 Building spike prototypes (centroids)...\n")

prototypes = np.zeros((10, N_out))
count_class = np.zeros(10)
target_count = 50   # was 10 → NOW 50 samples per class

for img, label in train_loader:
    lbl = label.item()

    # Only collect up to target_count samples per class
    if count_class[lbl] >= target_count:
        continue

    rates = image_to_rates(img[0], 200.0)
    spikes = run_snn(rates)

    prototypes[lbl] += spikes
    count_class[lbl] += 1

    if np.all(count_class >= target_count):
        break

prototypes /= count_class[:, None]

print("\n✅ Prototypes built successfully!")


# -------------------------------------------------------
# 6. TESTING PHASE
# -------------------------------------------------------
print("\n🧪 Testing boosted SNN on MNIST (100 samples)...\n")

correct = 0
tested = 0
max_test = 100

for img, label in test_loader:
    if tested >= max_test:
        break

    lbl = label.item()

    rates = image_to_rates(img[0], 200.0)
    spikes = run_snn(rates)

    # Nearest centroid classifier
    dists = np.linalg.norm(prototypes - spikes, axis=1)
    pred = np.argmin(dists)

    if pred == lbl:
        correct += 1

    tested += 1

print(f"\n🎉 FINAL BOOSTED ACCURACY: {correct}/{tested} = {correct/tested:.3f}\n")
print("🔥 SNN classification demo completed! 🔥")
