from RobotEnv import PickupBlockEnvironment
from Neuromorphic.SNN_Network import SNN_Network
import torch
import pybullet as p
import numpy as np
import random
from collections import deque
from snntorch import utils
from torch.amp import autocast, GradScaler
import time


NUM_ROBOTS = 2

def evolve_networks(networks, fitnesses, num_parents=NUM_ROBOTS, mutation_rate=0.1):
    # Select top-performing networks
    parents = sorted(zip(networks, fitnesses), key=lambda x: x[1], reverse=True)[:num_parents]
    parent_networks = [p[0] for p in parents]

    # Create offspring through mutation
    offspring = []
    for parent in parent_networks:
        child = SNN_Network()  # Create a new instance of the network
        child.load_state_dict(parent.state_dict())  # Copy weights from the parent

        # Mutate weights
        for param in child.parameters():
            if random.random() < mutation_rate:
                noise = torch.randn_like(param) * 0.1  # Add small random noise
                param.data += noise

        offspring.append(child)

    return parent_networks + offspring  # Return combined list of parents and offspring

device = "cuda:0" if torch.cuda.is_available() else "cpu"

networks = [SNN_Network(beta=0.95).to(device) for _ in range(NUM_ROBOTS)] # initialize multiple SNNs

envs = []
observations = []
prev_imgs = []
prev_spikes = []

rewards = [0 for _ in range(len(networks))]

print(networks)

for ii, network in enumerate(networks):
    render = True if ii == 0 else False
    envs.append(PickupBlockEnvironment(render=render))
    observations.append(envs[ii].reset())
    prev_imgs.append(torch.tensor(observations[-1][0]).view(320, 320, 4)[:, :, :3].to(device))
    prev_spikes.append(torch.zeros((1,3,320,320)).to(device))

evolved_networks = evolve_networks(networks, rewards, num_parents=NUM_ROBOTS // 2, mutation_rate=0.1)

networks = random.sample(evolved_networks, k=NUM_ROBOTS)

for net in networks:
    net.to(device)

action = envs[0].action_space.sample()

for epoch in range(100):

    for net_id, network in enumerate(networks):
        utils.reset(network)  # Reset hidden states for all neurons in the network
        envs[net_id].reset()  # Reset the environment for each network

    for steps in range(40):
        for robot_id, network in enumerate(networks):
            total_time_before = time.time()
            obs, reward = envs[robot_id].step(action)
            
            rewards[robot_id] += torch.tensor(reward).to(device)

            new_img = torch.tensor(obs[0]).view(320, 320, 4)[:, :, :3].to(device) 
            spiking_img = torch.abs(new_img - prev_imgs[robot_id]) > 0
            prev_imgs[robot_id] = new_img

            input_spikes = torch.masked_fill(torch.zeros((320,320, 3)).to(device) , spiking_img.to(device) , 1).to(device) 

            input_spikes = input_spikes.permute(2, 0, 1).unsqueeze(0).float().to(device)  # reshape to (1, 3, 320, 320)

            time_before = time.time()
            with torch.no_grad():
                with autocast(device_type=device, dtype=torch.float16):
                    spikes, mem = network(input_spikes) # forward pass through SNN

            time_after = time.time()

            inference_time = time_after - time_before

            prev_spikes[robot_id] = input_spikes.int()

            total_time = time.time() - total_time_before

            for ii, neuron in enumerate(spikes[0]):
                if(neuron.item() > 0):
                    if(ii > 12):
                        action[f"joint{ii - 12}"] = np.array(-1.0 + action[f"joint{ii - 12}"])
                    elif(ii < 13):
                        action[f"joint{ii}"] = np.array(1.0 + action[f"joint{ii}"])

        print(f"Epoch {epoch}, Step {steps}, Inference Time: {inference_time:.4f} seconds, Total Time: {total_time * NUM_ROBOTS:.4f} seconds")

    print(rewards)
    evolved_networks = evolve_networks(networks, rewards, num_parents=NUM_ROBOTS // 2, mutation_rate=0.1)

    networks = random.sample(evolved_networks, k=NUM_ROBOTS)

    for net in networks:
        net.to(device)

    rewards = [0 for _ in range(len(networks))]  # Reset rewards
