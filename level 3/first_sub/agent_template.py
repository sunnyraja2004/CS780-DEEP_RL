"""Submission template.

Edit `policy()` to generate actions from an observation.
The evaluator will import this file and call `policy(obs, rng)`.

Action space (strings): 'L45', 'L22', 'FW', 'R22', 'R45'
Observation: numpy array shape (18,), values are 0/1.
"""

"""Final Codabench Submission: Drunken Bounce + Aggressive Magnet."""

import os
import numpy as np
import torch
import torch.nn as nn
from collections import deque
from typing import Sequence

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

# --- MATCHING YOUR TRAINED POLICY NETWORK ---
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
_escape_phase = "NONE"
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
    global _state_buffer, _escape_phase, _escape_timer
    _load_once()
    
    is_stuck = int(obs[-1]) == 1
    
    if len(_state_buffer) == 0:
        for _ in range(4): _state_buffer.append(obs)
    else:
        _state_buffer.append(obs)
        
    # --- 1. THE DRUNKEN BOUNCE (Wall Escape) ---
    # By making the turn duration random, we guarantee it never gets stuck ping-ponging!
    if is_stuck and _escape_phase == "NONE":
        _escape_phase = "TURN"
        _escape_timer = int(rng.integers(3, 7)) # Random turn between 135 and 270 degrees
        
    if _escape_phase == "TURN":
        _escape_timer -= 1
        if _escape_timer <= 0:
            _escape_phase = "FWD"
            _escape_timer = 6 
        return "L45"
        
    if _escape_phase == "FWD":
        _escape_timer -= 1
        if _escape_timer <= 0:
            _escape_phase = "NONE"
            _state_buffer.clear()
            empty_obs = np.zeros_like(obs)
            for _ in range(4): _state_buffer.append(empty_obs)
        return "FW"
        
    # --- 2. AGGRESSIVE MAGNET MODE ---
    ir_hot = obs[16] == 1
    near_left_center = obs[7] == 1
    near_right_center = obs[9] == 1
    near_left_outer = obs[5] == 1
    near_right_outer = obs[11] == 1
    
    if ir_hot or near_left_center or near_right_center:
        return "FW"
    elif near_left_outer:
        return "L22"
    elif near_right_outer:
        return "R22"
        
    # --- 3. THE BLIND SWEEP ---
    stacked_obs = np.concatenate(_state_buffer)
    if np.sum(stacked_obs.reshape(4, 18)[:, :17]) == 0:
        if rng.random() < 0.20:
            return "L22"
        return "FW"
        
    # --- 4. THE PPO INTERCEPTOR ---
    x = torch.tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
    logits = _model(x)
    best = torch.argmax(logits, dim=1).item()
    
    return ACTIONS[best]