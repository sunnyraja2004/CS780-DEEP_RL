"""Final Codabench Submission: PPO + Smart Escape."""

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
_escape_timer = 0  # NEW: A tiny timer to manage our spin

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
    
    # Check the built-in environment sensor for being stuck against a wall
    is_stuck = int(obs[-1]) == 1
    
    # --- 1. MEMORY MANAGEMENT (No amnesia bugs!) ---
    if len(_state_buffer) == 0:
        for _ in range(4): _state_buffer.append(obs)
    else:
        _state_buffer.append(obs)
        
    # --- 2. THE SMART ESCAPE ---
    # If the agent hits a wall, trigger a short spin to break the lock
    if is_stuck and _escape_timer <= 0:
        _escape_timer = int(rng.integers(3, 6)) # Spin for 3 to 5 frames
        
    # Execute the spin (Notice we DO NOT drive forward, just turn)
    if _escape_timer > 0:
        _escape_timer -= 1
        return "L45" # Spin left
        
    # --- 3. PURE NEURAL NETWORK INFERENCE ---
    # Once the spin is over, the network instantly gets full control back
    stacked_obs = np.concatenate(_state_buffer)
    x = torch.tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
    logits = _model(x)
    
    best = torch.argmax(logits, dim=1).item()
    
    return ACTIONS[best]