"""Offline trainer: PPO Actor-Critic + 4-Frame Video Memory (Level 2)."""

from __future__ import annotations
import argparse, random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]

# --- PPO ACTOR-CRITIC WITH 72 INPUTS ---
class ActorCritic(nn.Module):
    def __init__(self, in_dim=72, n_actions=5): # Upgraded to 72 inputs!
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

    def act(self, state):
        logits = self.actor(state)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), self.critic(state)

    def evaluate(self, state, action):
        logits = self.actor(state)
        dist = Categorical(logits=logits)
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)
        return action_logprobs, state_values, dist_entropy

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
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--difficulty", type=int, default=2)
    ap.add_argument("--wall_obstacles", action="store_true", default=False)
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)

    # PPO Hyperparameters
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae_lambda", type=float, default=0.95)
    ap.add_argument("--clip_coef", type=float, default=0.2)
    ap.add_argument("--entropy_coef", type=float, default=0.01)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Training PPO with Video Memory on: {device.type.upper()} | Level: {args.difficulty}")

    OBELIX = import_obelix(args.obelix_py)

    model = ActorCritic().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    
    best_return = -float('inf')

    for ep in range(args.episodes):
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

        # --- VIDEO MEMORY BUFFER ---
        state_buffer = deque([obs]*4, maxlen=4)
        s = np.concatenate(state_buffer)

        states, actions, logprobs, rewards, values, dones = [], [], [], [], [], []

        # Data Collection
        for _ in range(args.max_steps):
            s_tensor = torch.FloatTensor(s).unsqueeze(0).to(device)
            with torch.no_grad():
                action, logprob, value = model.act(s_tensor)
            
            obs2, r, done = env.step(ACTIONS[action.item()], render=False)
            ep_ret += float(r)

            # Early termination for massive wall crash penalty (-200)
            train_done = done
            if r <= -100:  
                train_done = True

            states.append(s)
            actions.append(action.item())
            logprobs.append(logprob.item())
            rewards.append(r)
            values.append(value.item())
            dones.append(train_done)

            # Update memory
            state_buffer.append(obs2)
            s = np.concatenate(state_buffer)

            if train_done:
                break

        # PPO Update
        states_t = torch.FloatTensor(np.array(states)).to(device)
        actions_t = torch.LongTensor(actions).to(device)
        old_logprobs_t = torch.FloatTensor(logprobs).to(device)
        rewards_t = torch.FloatTensor(rewards).to(device)
        values_t = torch.FloatTensor(values).to(device)
        dones_t = torch.FloatTensor(dones).to(device)

        advantages = []
        gae = 0
        for t in reversed(range(len(rewards))):
            next_val = 0 if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + args.gamma * next_val * (1 - dones[t]) - values[t]
            gae = delta + args.gamma * args.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        advantages_t = torch.FloatTensor(advantages).to(device)
        returns_t = advantages_t + values_t
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        for _ in range(args.ppo_epochs):
            new_logprobs, state_values, dist_entropy = model.evaluate(states_t, actions_t)
            state_values = state_values.squeeze()

            ratios = torch.exp(new_logprobs - old_logprobs_t)
            surr1 = ratios * advantages_t
            surr2 = torch.clamp(ratios, 1.0 - args.clip_coef, 1.0 + args.clip_coef) * advantages_t
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = nn.functional.mse_loss(state_values, returns_t)

            loss = actor_loss + 0.5 * critic_loss - args.entropy_coef * dist_entropy.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

        if ep_ret > best_return: 
            best_return = ep_ret
            torch.save(model.state_dict(), args.out)
            print(f"*** New Best Blinking Box PPO Model! Return: {best_return:.1f} ***")

        if (ep + 1) % 50 == 0:
            print(f"Episode {ep+1}/{args.episodes} return={ep_ret:.1f}")

if __name__ == "__main__":
    main()