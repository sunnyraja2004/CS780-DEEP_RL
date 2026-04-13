"""Submission template.

Edit `policy()` to generate actions from an observation.
The evaluator will import this file and call `policy(obs, rng)`.

Action space (strings): 'L45', 'L22', 'FW', 'R22', 'R45'
Observation: numpy array shape (18,), values are 0/1.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from collections import deque
from typing import Sequence

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

# --- MATCHING POLICY NETWORK FROM SLIDES ---
class PolicyNetwork(nn.Module):
    def __init__(self, stateDim=72, actionDim=5, hDims=[128, 128]):
        super().__init__()
        self.inputLayer = nn.Linear(stateDim, hDims[0])
        self.hLayers = nn.ModuleList([nn.Linear(hDims[i], hDims[i+1]) for i in range(len(hDims)-1)])
        self.out = nn.Linear(hDims[-1], actionDim)

    def forward(self, states):
        l = torch.relu(self.inputLayer(states))
        for hLayer in self.hLayers:
            l = torch.relu(hLayer(l))
        logits = self.out(l)
        # Use Greedy evaluation for the Intercept phase!
        return torch.argmax(logits, dim=1)

_model = None
_state_buffer = deque(maxlen=4)

_escape_timer = 0
_escape_action = 0

def _load_once():
    global _model
    if _model is not None: return
    
    here = os.path.dirname(__file__)
    wpath = os.path.join(here, "weights.pth")
    
    if not os.path.exists(wpath): raise FileNotFoundError("weights.pth not found!")
        
    m = PolicyNetwork()
    sd = torch.load(wpath, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
    m.load_state_dict(sd, strict=True)
    m.eval()
    _model = m

@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _state_buffer, _escape_timer, _escape_action
    _load_once()
    
    # Check the Stuck Bit (Index 17)
    is_stuck = int(obs[-1]) == 1
    
    # Update Video Memory
    if len(_state_buffer) == 0:
        for _ in range(4): _state_buffer.append(obs)
    else:
        _state_buffer.append(obs)
        
    stacked_obs = np.concatenate(_state_buffer)
    
    # --- ROOMBA LOGIC CHECK ---
    # Reshape the 72-length array into 4 frames of 18 bits
    obs_matrix = stacked_obs.reshape(4, 18)
    # If the sum of the first 17 bits across all 4 frames is 0, we are blind!
    box_seen = np.sum(obs_matrix[:, :17]) > 0
    
    # --- 1. STUCK BIT ESCAPE REFLEX (The Bounce) ---
    if is_stuck and _escape_timer == 0:
        _escape_timer = int(rng.integers(5, 9)) # Turn longer to bounce off cleanly
        _escape_action = int(rng.choice([0, 4])) # Hard Left or Hard Right

    if _escape_timer > 0:
        _escape_timer -= 1
        return ACTIONS[_escape_action]

    # --- 2. ROOMBA SEARCH MODE (The Sweep) ---
    if not box_seen:
        # We see nothing. Drive straight forward at max speed to find it.
        return ACTIONS[2] # "FW"
    
    # --- 3. PPO INTERCEPT MODE (The Kill) ---
    # The box is visible! Let the neural network take over.
    x = torch.tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
    best = _model(x).item()

    return ACTIONS[best]