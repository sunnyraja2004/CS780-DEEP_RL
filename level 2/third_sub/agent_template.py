"""Submission template.

Edit `policy()` to generate actions from an observation.
The evaluator will import this file and call `policy(obs, rng)`.

Action space (strings): 'L45', 'L22', 'FW', 'R22', 'R45'
Observation: numpy array shape (18,), values are 0/1.
"""

"""Submission template for Stateless 18-Input Dueling DDQN."""

import os
import numpy as np
import torch
import torch.nn as nn
from collections import deque
from typing import Sequence

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

# --- MATCHING 72-INPUT PPO ARCHITECTURE ---
class ActorCritic(nn.Module):
    def __init__(self, in_dim=72, n_actions=5):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, n_actions)
        )
        self.critic = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def act_greedy(self, state):
        logits = self.actor(state)
        return torch.argmax(logits, dim=1)

_model = None
_state_buffer = deque(maxlen=4)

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
    global _state_buffer
    _load_once()
    
    # --- VIDEO MEMORY STACKING ---
    if len(_state_buffer) == 0:
        for _ in range(4): _state_buffer.append(obs)
    else:
        _state_buffer.append(obs)
        
    stacked_obs = np.concatenate(_state_buffer)
    
    # 5% Randomness to break infinite loops
    if rng.random() < 0.05:
        action_idx = int(rng.integers(len(ACTIONS)))
        return ACTIONS[action_idx]
    
    x = torch.tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
    best = _model.act_greedy(x).item()

    return ACTIONS[best]