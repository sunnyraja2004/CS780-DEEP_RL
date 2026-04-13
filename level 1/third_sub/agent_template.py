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

class DQN(nn.Module):
    def __init__(self, in_dim=72, n_actions=5): # 72 inputs for 4 stacked frames
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

_model = None
_last_action = None
_repeat_count = 0
_MAX_REPEAT = 2
_CLOSE_Q_DELTA = 0.05
_state_buffer = deque(maxlen=4) # Buffer to hold the last 4 frames

def _load_once():
    """Load the trained model and weights just once."""
    global _model
    if _model is not None:
        return
    
    here = os.path.dirname(__file__)
    wpath = os.path.join(here, "weights.pth")
    
    if not os.path.exists(wpath):
        raise FileNotFoundError(
            "weights.pth not found next to agent_template.py. Train offline and include it in the submission zip."
        )
        
    m = DQN()
    sd = torch.load(wpath, map_location="cpu")
    
    # Handle different saving formats gracefully
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
        
    m.load_state_dict(sd, strict=True)
    m.eval()
    _model = m

@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    """Take an observation, stack it with past frames, and predict the best action."""
    global _last_action, _repeat_count, _state_buffer
    
    # 1. Ensure the model is loaded
    _load_once()
    
    # 2. Frame Stacking Logic
    if len(_state_buffer) == 0:
        # First step of the episode: fill buffer with 4 copies of the initial frame
        for _ in range(4):
            _state_buffer.append(obs)
    else:
        # Subsequent steps: add the newest frame (the oldest is automatically removed)
        _state_buffer.append(obs)
        
    # Flatten the 4 arrays of shape (18,) into a single array of shape (72,)
    stacked_obs = np.concatenate(_state_buffer)
    
    # 3. Neural Network Prediction
    x = torch.tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
    q = _model(x).squeeze(0).cpu().numpy()
    best = int(np.argmax(q))

    # 4. Action Smoothing Logic (Anti-Jitter)
    if _last_action is not None:
        order = np.argsort(-q)
        best_q, second_q = float(q[order[0]]), float(q[order[1]])
        
        # If the top two actions are almost equally good, avoid flip-flopping
        if (best_q - second_q) < _CLOSE_Q_DELTA:
            if _repeat_count < _MAX_REPEAT:
                best = _last_action
                _repeat_count += 1
            else:
                _repeat_count = 0
        else:
            _repeat_count = 0

    _last_action = best
    return ACTIONS[best]