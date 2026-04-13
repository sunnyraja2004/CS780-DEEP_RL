"""Submission template.

Edit `policy()` to generate actions from an observation.
The evaluator will import this file and call `policy(obs, rng)`.

Action space (strings): 'L45', 'L22', 'FW', 'R22', 'R45'
Observation: numpy array shape (18,), values are 0/1.
"""

"""Submission template for Level 2 (Memory Intact + Stuck-Bit Escape)."""

import os
import numpy as np
import torch
import torch.nn as nn
from collections import deque
from typing import Sequence

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

class ActorCritic(nn.Module):
    def __init__(self, in_dim=72, n_actions=5): 
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(in_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, n_actions)
        )
        # We don't need the critic for inference, but must define it to load the weights
        self.critic = nn.Sequential(
            nn.Linear(in_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 1)
        )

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
        
    m = ActorCritic()
    sd = torch.load(wpath, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
    m.load_state_dict(sd, strict=True)
    m.eval()
    _model = m

@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _state_buffer, _escape_timer, _escape_action
    _load_once()
    
    # 1. Check the official Stuck Bit (Index 17)
    is_stuck = int(obs[-1]) == 1
    
    # 2. Maintain Video Memory (Crucial for Blinking Box!)
    if len(_state_buffer) == 0:
        for _ in range(4): _state_buffer.append(obs)
    else:
        _state_buffer.append(obs)
        
    stacked_obs = np.concatenate(_state_buffer)
    
    # 3. Deterministic Escape Reflex
    if is_stuck and _escape_timer == 0:
        _escape_timer = 4
        _escape_action = int(rng.choice([0, 4])) 

    if _escape_timer > 0:
        _escape_timer -= 1
        return ACTIONS[_escape_action]
    
    # 4. Trust the Network!
    x = torch.tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
    logits = _model.actor(x)
    best = torch.argmax(logits, dim=1).item()

    return ACTIONS[best]