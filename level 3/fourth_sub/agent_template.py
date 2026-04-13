"""Submission template.

Edit `policy()` to generate actions from an observation.
The evaluator will import this file and call `policy(obs, rng)`.

Action space (strings): 'L45', 'L22', 'FW', 'R22', 'R45'
Observation: numpy array shape (18,), values are 0/1.
"""

"""Submission template for Level 2 (Memory Intact + Stuck-Bit Escape)."""

"""Level 3 Evaluator: Deterministic Search + PPO Intercept."""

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
        self.critic = nn.Sequential(
            nn.Linear(in_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 1)
        )

_model = None
_state_buffer = deque(maxlen=4)
_search_counter = 0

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
    global _state_buffer, _search_counter
    _load_once()
    
    # Update memory
    if len(_state_buffer) == 0:
        for _ in range(4): _state_buffer.append(obs)
    else:
        _state_buffer.append(obs)
    stacked_obs = np.concatenate(_state_buffer)
    
    # Check if box is currently visible in ANY frame of memory
    box_visible = np.sum(stacked_obs.reshape(4, 18)[:, :17]) > 0
    stuck = obs[17] == 1

    # 1. EMERGENCY RECOVERY: If stuck against a wall, turn hard
    if stuck:
        _search_counter = 0
        return ACTIONS[0] # L45

    # 2. RADAR SWEEP: If blind, move forward and turn occasionally to sweep
    if not box_visible:
        _search_counter += 1
        if _search_counter % 15 < 12:
            return ACTIONS[2] # FW (Systematic sweep)
        else:
            return ACTIONS[3] # R22 (Gentle curve to cover area)

    # 3. INTERCEPT: Box found! Use the PPO brain
    _search_counter = 0
    x = torch.tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
    logits = _model.actor(x)
    return ACTIONS[torch.argmax(logits, dim=1).item()]