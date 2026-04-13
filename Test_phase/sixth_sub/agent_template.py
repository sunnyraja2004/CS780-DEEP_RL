"""Final Codabench Submission: Pure PPO Neural Network."""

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
# Deque automatically drops the oldest frame when a new one is added
_state_buffer = deque(maxlen=4)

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
    global _state_buffer
    _load_once()
    
    # --- 1. MEMORY MANAGEMENT ---
    # Populate initial buffer if empty, otherwise add the new frame
    if len(_state_buffer) == 0:
        for _ in range(4): _state_buffer.append(obs)
    else:
        _state_buffer.append(obs)
        
    # Flatten the 4 frames into a single 72-dimension array
    stacked_obs = np.concatenate(_state_buffer)
    
    # --- 2. PURE NEURAL NETWORK INFERENCE ---
    # Convert to tensor, add batch dimension, and pass to the model
    x = torch.tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
    logits = _model(x)
    
    # Select the action with the highest probability
    best = torch.argmax(logits, dim=1).item()
    
    return ACTIONS[best]