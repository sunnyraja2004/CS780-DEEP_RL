"""Final Codabench Submission: Radar Sweep + Pure PPO."""

import os
import numpy as np
import torch
import torch.nn as nn
from collections import deque
from typing import Sequence

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

# --- THE TRAINED POLICY NETWORK ---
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
        return logits

_model = None
_state_buffer = deque(maxlen=4)
_escape_timer = 0
_escape_dir = "L45"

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
    global _state_buffer, _escape_timer, _escape_dir
    _load_once()
    
    is_stuck = int(obs[-1]) == 1
    # Check if ANY of the 17 sensors are currently detecting something
    sees_something = np.sum(obs[:17]) > 0 
    
    # Maintain memory
    if len(_state_buffer) == 0:
        for _ in range(4): _state_buffer.append(obs)
    else:
        _state_buffer.append(obs)
        
    # --- 1. PRIORITY ESCAPE ---
    if is_stuck and _escape_timer <= 0:
        _escape_timer = int(rng.integers(6, 12)) # Long enough to face away from the wall
        _escape_dir = "L45" if rng.random() > 0.5 else "R45"
        
    if _escape_timer > 0:
        _escape_timer -= 1
        return _escape_dir
        
    # --- 2. PPO ENGAGEMENT (When target is visible) ---
    if sees_something:
        stacked_obs = np.concatenate(_state_buffer)
        x = torch.tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
        logits = _model(x)
        best = torch.argmax(logits, dim=1).item()
        return ACTIONS[best]
        
    # --- 3. RADAR SWEEP (When blind) ---
    # Drive forward, but occasionally bank left to create a large scanning circle
    if rng.random() < 0.15:
        return "L22"
    return "FW"