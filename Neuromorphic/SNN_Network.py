import torch, torch.nn as nn
import snntorch as snn
from snntorch import surrogate
from snntorch import utils
import pybullet as p
import time
import pybullet_data
import matplotlib.pyplot as plt

from snntorch import spikeplot as splt


class SNN_Network(nn.Module):
    def __init__(self, spike_grad_l=surrogate.fast_sigmoid(), spike_grad_cnn = surrogate.straight_through_estimator(), beta=0.5):
        super(SNN_Network, self).__init__()

        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 3, bias=False),
            nn.MaxPool2d(3),
            snn.Leaky(beta=beta, init_hidden=True, spike_grad=spike_grad_l),
            nn.Conv2d(32, 32, 3, bias=False),
            nn.MaxPool2d(3),
            snn.Leaky(beta=beta, init_hidden=True, spike_grad=spike_grad_l),
            nn.Conv2d(32, 32, 3, bias=False),
            nn.MaxPool2d(3),
            snn.Leaky(beta=beta, init_hidden=True, spike_grad=spike_grad_l),
            nn.Flatten(),
            nn.Linear(3200, 26),
            snn.Leaky(beta=beta, init_hidden=True, spike_grad=spike_grad_l, output=True)
        )

    def forward(self, x):
        x = self.network(x)
        return x 


if __name__ == "__main__":
    num_steps = 50 # number of time steps
    batch_size = 1
    beta = 0.5  # neuron decay rate
    spike_grad = surrogate.fast_sigmoid() # surrogate gradient

    net = SNN_Network(beta=beta) # initialize network

    data_in = torch.randn(num_steps, batch_size, 3, 28, 28) # random input data
    spike_recording = [] # record spikes over time
    membrane_potential_recording = [] # record membrane potentials over time
    utils.reset(net) # reset/initialize hidden states for all neurons

    for step in range(num_steps): # loop over time
        spike, state = net(data_in[step]) # one time step of forward-pass
        spike_recording.append(spike) # record spikes in list
        membrane_potential_recording.append(state) # record membrane potentials in list
    
    spike_recording = torch.stack(spike_recording)
    membrane_potential_recording = torch.stack(membrane_potential_recording)
