"""
train_snntorch_small_viz.py

- Trains a tiny SNN (2 layers with LIF neurons) on random toy data.
- Visualizes spike rasters and membrane potential traces for a single sample.
- Purpose: learn the training loop, surrogate gradients, and spiking behavior.
"""

import torch
import torch.nn as nn
import snntorch as snn
import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple

# -------------------------
# Hyperparameters / config
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_inputs = 100       # input dimensionality
num_hidden = 64        # neurons in hidden LIF layer
num_outputs = 10       # output neurons (classes)
num_steps = 25         # time steps per sample (temporal dimension)
batch_size = 32
num_epochs = 5
lr = 1e-3
seed = 123

torch.manual_seed(seed)
np.random.seed(seed)

# -------------------------
# Toy dataset (random)
# -------------------------
# x: shape (batch, time, features)
# y: shape (batch,) integer class labels
def generate_toy_batch(batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(batch_size, num_steps, num_inputs, device=device)
    y = torch.randint(0, num_outputs, (batch_size,), device=device)
    return x, y

# -------------------------
# Small SNN model
# -------------------------
class SmallSNN(nn.Module):
    """
    Input (fc) -> LIF -> fc -> LIF
    We record spikes and membrane potentials across timesteps.
    """
    def __init__(self, n_input, n_hidden, n_output, beta=0.9):
        super().__init__()
        self.fc1 = nn.Linear(n_input, n_hidden)
        self.lif1 = snn.Leaky(beta=beta)   # hidden LIF
        self.fc2 = nn.Linear(n_hidden, n_output)
        self.lif2 = snn.Leaky(beta=beta)   # output LIF

    def forward(self, x):
        batch = x.size(0)
        steps = x.size(1)

        spk1_rec, mem1_rec, spk2_rec, mem2_rec = [], [], [], []

        mem1 = self.lif1.init_leaky()  # initialize hidden states
        mem2 = self.lif2.init_leaky()

        for t in range(steps):
            # Detach states to prevent graph accumulation
            mem1 = mem1.detach()
            mem2 = mem2.detach()

            cur1 = self.fc1(x[:, t])
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            spk1_rec.append(spk1)
            mem1_rec.append(mem1)
            spk2_rec.append(spk2)
            mem2_rec.append(mem2)

        return (
            torch.stack(spk1_rec, dim=1),
            torch.stack(mem1_rec, dim=1),
            torch.stack(spk2_rec, dim=1),
            torch.stack(mem2_rec, dim=1),
        )


        return spk1_rec, mem1_rec, spk2_rec, mem2_rec

# -------------------------
# Training utilities
# -------------------------
def rate_from_spikes(spk_rec: torch.Tensor) -> torch.Tensor:
    """
    Convert spikes over time to firing rate feature per neuron:
    spk_rec: (batch, time, neurons) -> rates: (batch, neurons)
    """
    return spk_rec.mean(dim=1)   # average across time steps

def train_one_epoch(net, opt, loss_fn):
    net.train()
    x, y = generate_toy_batch(batch_size)
    spk1, mem1, spk2, mem2 = net(x)
    rates = rate_from_spikes(spk2)   # take output-layer rates for classification
    loss = loss_fn(rates, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()

# -------------------------
# Visualization helpers
# -------------------------
def plot_raster(spk_rec: torch.Tensor, title="Spike raster (neurons x time)", neurons_to_show: int = 32):
    """
    spk_rec: (batch, time, neurons)
    Shows an image where each row is a neuron and columns are timesteps.
    We plot the first sample in batch.
    neurons_to_show: number of top neurons to display (from index 0).
    """
    spk = spk_rec[0].detach().cpu().numpy()   # (time, neurons)
    # transpose to (neurons, time) for raster plot
    spk = spk.T
    n_show = min(neurons_to_show, spk.shape[0])
    plt.figure(figsize=(8, max(2, n_show*0.12)))
    plt.title(title)
    plt.xlabel("Time step")
    plt.ylabel("Neuron index")
    plt.imshow(spk[:n_show, :], aspect="auto", interpolation="nearest")
    plt.colorbar(label="spike (0/1 or probability)")
    plt.tight_layout()

def plot_membrane_traces(mem_rec: torch.Tensor, neuron_indices=None, title="Membrane potentials"):
    """
    mem_rec: (batch, time, neurons)
    neuron_indices: list/array of neuron indices to plot (defaults to first 6)
    Plots membrane voltage vs time for chosen neurons (first sample in batch).
    """
    mem = mem_rec[0].detach().cpu().numpy()   # (time, neurons)
    steps = mem.shape[0]
    if neuron_indices is None:
        neuron_indices = list(range(min(6, mem.shape[1])))

    plt.figure(figsize=(8, 3 + 0.5*len(neuron_indices)))
    plt.title(title)
    for idx in neuron_indices:
        plt.plot(np.arange(steps), mem[:, idx], label=f"neuron {idx}")
    plt.xlabel("Time step")
    plt.ylabel("Membrane potential")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.2)
    plt.tight_layout()

# -------------------------
# Main: train small net and visualize
# -------------------------
def main():
    net = SmallSNN(num_inputs, num_hidden, num_outputs, beta=0.9).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    # Quick training loop on random data (for demonstration)
    print(f"Training on device: {device}")
    for epoch in range(num_epochs):
        loss = train_one_epoch(net, opt, loss_fn)
        print(f"Epoch {epoch+1}/{num_epochs} | Loss: {loss:.4f}")

    # Pick a single sample from a fresh batch to visualize network dynamics
    x_vis, y_vis = generate_toy_batch(1)
    spk1_rec, mem1_rec, spk2_rec, mem2_rec = net(x_vis)

    # Plot hidden-layer spike raster and membrane
    plot_raster(spk1_rec, title="Hidden layer spike raster (hidden neurons x time)", neurons_to_show=32)
    plot_membrane_traces(mem1_rec, neuron_indices=[0,1,2,3,4,5], title="Hidden layer membrane traces (sample 0)")

    # Plot output-layer spike raster and membrane
    plot_raster(spk2_rec, title="Output layer spike raster (output neurons x time)", neurons_to_show=num_outputs)
    plot_membrane_traces(mem2_rec, neuron_indices=list(range(min(6, num_outputs))), title="Output layer membrane traces (sample 0)")

    plt.show()

if __name__ == "__main__":
    main()
