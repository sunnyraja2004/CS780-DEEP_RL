"""Final Codabench Submission: Pure PPO + Strict 180 Bounce."""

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
    global _state_buffer, _escape_timer
    _load_once()
    
    is_stuck = int(obs[-1]) == 1
    
    # --- 1. PERFECT MEMORY ---
    if len(_state_buffer) == 0:
        for _ in range(4): _state_buffer.append(obs)
    else:
        _state_buffer.append(obs)
        
    # --- 2. STRICT 180-DEGREE BOUNCE ---
    # If we hit a wall, initiate a 4-step turn (4 * 45 = 180 degrees)
    if is_stuck and _escape_timer <= 0:
        _escape_timer = 4 
        
    # Execute the turn. Do NOT wipe memory. Do NOT guess.
    if _escape_timer > 0:
        _escape_timer -= 1
        return "L45"
        
    # --- 3. PURE PPO CONTROL ---
    stacked_obs = np.concatenate(_state_buffer)
    x = torch.tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
    logits = _model(x)
    best = torch.argmax(logits, dim=1).item()
    
    return ACTIONS[best]