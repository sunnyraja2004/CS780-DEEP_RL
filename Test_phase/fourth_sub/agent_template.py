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

# --- EXACT MATCH TO YOUR TRAINER ---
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
    
    is_stuck = int(obs[-1]) == 1
    
    if len(_state_buffer) == 0:
        for _ in range(4): _state_buffer.append(obs)
    else:
        _state_buffer.append(obs)
        
    stacked_obs = np.concatenate(_state_buffer)
    
    # Check if the box is visible in ANY of the 4 memory frames
    # (We sum the first 17 sensor bits across all 4 frames)
    box_seen = np.sum(stacked_obs.reshape(4, 18)[:, :17]) > 0
    
    # --- 1. WALL BOUNCE REFLEX ---
    if is_stuck and _escape_timer == 0:
        _escape_timer = int(rng.integers(4, 8)) # Turn slightly longer to face open space
        _escape_action = int(rng.choice([0, 4])) # Hard Left or Hard Right

    if _escape_timer > 0:
        _escape_timer -= 1
        return ACTIONS[_escape_action]
    
    # --- 2. THE BLIND SWEEP ---
    # If the box is invisible/lost, sweep forward to find it!
    if not box_seen:
        return "FW"
    
    # --- 3. PPO INTERCEPT BRAIN ---
    # The box is visible! Let the trained neural network hunt it down.
    x = torch.tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
    best = _model(x).item()

    return ACTIONS[best]