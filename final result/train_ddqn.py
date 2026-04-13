"""Offline trainer: PPO Super-Trainer (Optimized for Speed) with Checkpointing."""

from __future__ import annotations
import os
import argparse
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]

# --- SLIDE ARCHITECTURE: SEPARATED NETWORKS ---
class PolicyNetwork(nn.Module):
    def __init__(self, stateDim=72, actionDim=5, hDims=[128, 128]):
        super().__init__()
        self.inputLayer = nn.Linear(stateDim, hDims[0])
        self.hLayers = nn.ModuleList([nn.Linear(hDims[i], hDims[i+1]) for i in range(len(hDims)-1)])
        self.out = nn.Linear(hDims[-1], actionDim)

    def get_dist(self, states):
        l = torch.relu(self.inputLayer(states))
        for hLayer in self.hLayers:
            l = torch.relu(hLayer(l))
        logits = self.out(l)
        return Categorical(logits=logits)

    def forward(self, states):
        l = torch.relu(self.inputLayer(states))
        for hLayer in self.hLayers:
            l = torch.relu(hLayer(l))
        logits = self.out(l)
        return torch.argmax(logits, dim=1)

class ValueNetwork(nn.Module):
    def __init__(self, stateDim=72, hDims=[128, 128]):
        super().__init__()
        self.inputLayer = nn.Linear(stateDim, hDims[0])
        self.hLayers = nn.ModuleList([nn.Linear(hDims[i], hDims[i+1]) for i in range(len(hDims)-1)])
        self.out = nn.Linear(hDims[-1], 1)

    def forward(self, states):
        l = torch.relu(self.inputLayer(states))
        for hLayer in self.hLayers:
            l = torch.relu(hLayer(l))
        return self.out(l)

def import_obelix(obelix_py: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="weights.pth")
    ap.add_argument("--episodes", type=int, default=5000) # Increased to allow continued training
    ap.add_argument("--max_steps", type=int, default=2000)
    ap.add_argument("--difficulty", type=int, default=3)
    ap.add_argument("--wall_obstacles", action="store_true", default=True)
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)

    # --- NEW CHECKPOINTING ARGS ---
    ap.add_argument("--resume", type=str, default=None, help="Path to checkpoint.pth or weights.pth to resume training")
    ap.add_argument("--checkpoint_interval", type=int, default=50, help="Save full state every N episodes")
    ap.add_argument("--override_start_ep", type=int, default=0, help="Manually set starting episode if loading basic weights.pth")

    # Slide Hyperparameters
    ap.add_argument("--policy_lr", type=float, default=3e-4)
    ap.add_argument("--value_lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip_range", type=float, default=0.2)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--policy_epochs", type=int, default=4)
    ap.add_argument("--value_epochs", type=int, default=4)
    ap.add_argument("--policy_stopping_kl", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f" Training Optimized PPO Super-Trainer on: {device.type.upper()} | Level: {args.difficulty}")

    OBELIX = import_obelix(args.obelix_py)

    pNetwork = PolicyNetwork().to(device)
    vNetwork = ValueNetwork().to(device)
    
    pOptimizer = optim.Adam(pNetwork.parameters(), lr=args.policy_lr)
    vOptimizer = optim.Adam(vNetwork.parameters(), lr=args.value_lr)
    
    start_ep = 0
    best_return = -float('inf')

    # --- SMART RESUME LOGIC ---
    if args.resume and os.path.exists(args.resume):
        print(f" Loading state from {args.resume}...")
        checkpoint = torch.load(args.resume, map_location=device)
        
        # Check if it's a full checkpoint dictionary from our new system
        if isinstance(checkpoint, dict) and 'p_state_dict' in checkpoint:
            pNetwork.load_state_dict(checkpoint['p_state_dict'])
            vNetwork.load_state_dict(checkpoint['v_state_dict'])
            pOptimizer.load_state_dict(checkpoint['p_opt_state'])
            vOptimizer.load_state_dict(checkpoint['v_opt_state'])
            start_ep = checkpoint['episode'] + 1
            best_return = checkpoint['best_return']
            print(f" Full checkpoint loaded! Resuming exactly at Episode {start_ep} | Previous Best: {best_return:.1f}")
        else:
            # Fallback: It's just a pure weights.pth file (like the one you have now)
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                pNetwork.load_state_dict(checkpoint["state_dict"])
            else:
                pNetwork.load_state_dict(checkpoint)
            start_ep = args.override_start_ep
            print(f" Partial weights loaded (No Optimizer/Value Network state). Starting counter at Episode {start_ep}.")

    # --- TRAINING LOOP (Now using start_ep) ---
    for ep in range(start_ep, args.episodes):
        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            wall_obstacles=args.wall_obstacles,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
            seed=args.seed + ep,
        )
        obs = env.reset(seed=args.seed + ep)
        ep_ret = 0.0

        state_buffer = deque([obs]*4, maxlen=4)
        s = np.concatenate(state_buffer)

        # Pre-allocate lists for speed
        states, actions, logprobs, rewards, values, dones = [], [], [], [], [], []

        for _ in range(args.max_steps):
            # Optimized tensor casting
            s_tensor = torch.as_tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
            
            with torch.no_grad():
                distrib = pNetwork.get_dist(s_tensor)
                action = distrib.sample()
                logp_val = distrib.log_prob(action)
                v_val = vNetwork(s_tensor)
            
            obs2, r, done = env.step(ACTIONS[action.item()], render=False)
            ep_ret += float(r)

            train_done = done
            if r <= -100: train_done = True

            states.append(s)
            actions.append(action.item())
            logprobs.append(logp_val.item())
            rewards.append(r)
            values.append(v_val.item())
            dones.append(train_done)

            state_buffer.append(obs2)
            s = np.concatenate(state_buffer)

            if train_done: break

        # --- OPTIMIZED GAE CALCULATION ---
        states_t = torch.as_tensor(np.array(states), dtype=torch.float32, device=device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=device)
        old_logprobs_t = torch.as_tensor(logprobs, dtype=torch.float32, device=device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        values_t = torch.as_tensor(values, dtype=torch.float32, device=device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=device)

        # Pre-allocate numpy array to eliminate O(N^2) list insertion delays
        advantages_np = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_val = 0.0 if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + args.gamma * next_val * (1.0 - dones[t]) - values[t]
            gae = delta + args.gamma * args.lam * (1.0 - dones[t]) * gae
            advantages_np[t] = gae
        
        advantages_t = torch.as_tensor(advantages_np, dtype=torch.float32, device=device)
        returns_t = advantages_t + values_t
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # --- OPTIMIZED POLICY UPDATE ---
        for e in range(args.policy_epochs):
            distrib = pNetwork.get_dist(states_t)
            logPs_eval = distrib.log_prob(actions_t)
            entropies_eval = distrib.entropy()

            ratios = torch.exp(logPs_eval - old_logprobs_t)
            surr1 = ratios * advantages_t
            surr2 = torch.clamp(ratios, 1.0 - args.clip_range, 1.0 + args.clip_range) * advantages_t
            
            pLoss = -torch.min(surr1, surr2).mean()
            entropyLoss = -1.0 * args.beta * torch.mean(entropies_eval)
            loss = pLoss + entropyLoss

            pOptimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(pNetwork.parameters(), 0.5)
            pOptimizer.step()

            # Fast KL Stopping Rule (Eliminated redundant forward pass!)
            kl = torch.mean(old_logprobs_t - logPs_eval.detach())
            if kl > args.policy_stopping_kl:
                break

        # --- OPTIMIZED VALUE UPDATE ---
        for e in range(args.value_epochs):
            vs_p = vNetwork(states_t).squeeze()
            
            vs_p_clipped = torch.clamp(vs_p - values_t, -args.clip_range, args.clip_range)
            vs_p_clipped = values_t + vs_p_clipped
            
            vLoss1 = (returns_t - vs_p) ** 2
            vLoss2 = (returns_t - vs_p_clipped) ** 2
            vLoss = torch.mean(0.5 * torch.max(vLoss1, vLoss2))

            vOptimizer.zero_grad()
            vLoss.backward()
            nn.utils.clip_grad_norm_(vNetwork.parameters(), 0.5)
            vOptimizer.step()

        # --- SAVE BEST MODEL (Unchanged) ---
        if ep_ret > best_return: 
            best_return = ep_ret
            torch.save(pNetwork.state_dict(), args.out)
            print(f"*** New Best Level 3 PPO Policy! Return: {best_return:.1f} ***")

        # --- NEW: SAVE FULL CHECKPOINT EVERY 50 EPISODES ---
        if (ep + 1) % args.checkpoint_interval == 0:
            checkpoint = {
                'episode': ep,
                'p_state_dict': pNetwork.state_dict(),
                'v_state_dict': vNetwork.state_dict(),
                'p_opt_state': pOptimizer.state_dict(),
                'v_opt_state': vOptimizer.state_dict(),
                'best_return': best_return
            }
            # Save to kaggle working directory
            torch.save(checkpoint, "/kaggle/working/latest_checkpoint.pth")
            print(f" Checkpoint saved at Episode {ep+1} | Return={ep_ret:.1f}")

        if (ep + 1) % 50 == 0:
            print(f"Episode {ep+1}/{args.episodes} return={ep_ret:.1f}")

if __name__ == "__main__":
    main()