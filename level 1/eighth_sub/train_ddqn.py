"""Offline trainer: Dueling DDQN matching course design choices."""

from __future__ import annotations
import argparse, random, math
from collections import deque
from dataclasses import dataclass
from typing import Deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]

# --- CHOICE 2 & 3: DUELING ARCHITECTURE (512, 128) ---
class DQN(nn.Module):
    def __init__(self, in_dim=72, n_actions=5): 
        super().__init__()
        # Shared Feature Layer
        self.feature = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU()
        )
        # Value Stream
        self.value_stream = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        # Advantage Stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions)
        )

    def forward(self, x):
        features = self.feature(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Combine them
        qvals = values + (advantages - advantages.mean(dim=1, keepdim=True))
        return qvals

@dataclass
class Transition:
    s: np.ndarray
    a: int
    r: float
    s2: np.ndarray
    done: bool

class Replay:
    def __init__(self, cap: int):
        self.buf: Deque[Transition] = deque(maxlen=cap)
    def add(self, t: Transition):
        self.buf.append(t)
    def sample(self, batch: int):
        idx = np.random.choice(len(self.buf), size=batch, replace=False)
        items = [self.buf[i] for i in idx]
        s = np.stack([it.s for it in items]).astype(np.float32)
        a = np.array([it.a for it in items], dtype=np.int64)
        r = np.array([it.r for it in items], dtype=np.float32)
        s2 = np.stack([it.s2 for it in items]).astype(np.float32)
        d = np.array([it.done for it in items], dtype=np.float32)
        return s, a, r, s2, d
    def __len__(self): return len(self.buf)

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
    
    # --- SLIDE DESIGN CHOICES IMPLEMENTED ---
    ap.add_argument("--episodes", type=int, default=1500) 
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--difficulty", type=int, default=1)
    ap.add_argument("--wall_obstacles", action="store_true", default=False)
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)

    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=0.0007) # CHOICE 7: RMSProp lr
    ap.add_argument("--batch", type=int, default=64)    # CHOICE 9: Batch=64
    ap.add_argument("--replay", type=int, default=50000)# CHOICE 9: Max=50000
    ap.add_argument("--warmup", type=int, default=320)  # CHOICE 9: Min=320
    ap.add_argument("--tau", type=float, default=0.1)   # CHOICE 10: Polyak tau=0.1
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.3) # CHOICE 10: Decay to 0.3
    ap.add_argument("--eps_decay_steps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Training Course-Accurate Dueling DDQN on: {device.type.upper()}")

    OBELIX = import_obelix(args.obelix_py)

    q = DQN().to(device)
    tgt = DQN().to(device)
    tgt.load_state_dict(q.state_dict())
    tgt.eval()

    # CHOICE 7: RMSProp Optimizer
    opt = optim.RMSprop(q.parameters(), lr=args.lr)
    replay = Replay(args.replay)
    steps = 0

    # Exponential Epsilon Decay
    def eps_by_step(t):
        if t >= args.eps_decay_steps:
            return args.eps_end
        # Exponential curve hitting ~0.3 at 20000 steps
        return args.eps_end + (args.eps_start - args.eps_end) * math.exp(-3.0 * t / args.eps_decay_steps)
    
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
        
        state_buffer = deque([obs]*4, maxlen=4)
        s = np.concatenate(state_buffer)

        for _ in range(args.max_steps):
            eps = eps_by_step(steps)
            if np.random.rand() < eps:
                a = np.random.randint(len(ACTIONS))
            else:
                with torch.no_grad():
                    s_tensor = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                    qs = q(s_tensor).squeeze(0).cpu().numpy()
                a = int(np.argmax(qs))

            obs2, r, done = env.step(ACTIONS[a], render=False)
            ep_ret += float(r)
            
            # Keep our early termination logic for wall crashes!
            train_done = done
            if r <= -100: 
                train_done = True
            
            state_buffer.append(obs2)
            s2 = np.concatenate(state_buffer)
            
            replay.add(Transition(s=s, a=a, r=float(r), s2=s2, done=bool(train_done)))
            s = s2
            steps += 1

            if len(replay) >= max(args.warmup, args.batch) and steps % 4 == 0:
                sb, ab, rb, s2b, db = replay.sample(args.batch)
                sb_t = torch.tensor(sb, device=device)
                ab_t = torch.tensor(ab, device=device)
                rb_t = torch.tensor(rb, device=device)
                s2b_t = torch.tensor(s2b, device=device)
                db_t = torch.tensor(db, device=device)

                with torch.no_grad():
                    next_q = q(s2b_t)
                    next_a = torch.argmax(next_q, dim=1)
                    next_q_tgt = tgt(s2b_t)
                    next_val = next_q_tgt.gather(1, next_a.unsqueeze(1)).squeeze(1)
                    y = rb_t + args.gamma * (1.0 - db_t) * next_val

                # CHOICE 6: Huber Loss (Smooth L1)
                pred = q(sb_t).gather(1, ab_t.unsqueeze(1)).squeeze(1)
                loss = nn.functional.smooth_l1_loss(pred, y)

                opt.zero_grad()
                loss.backward()
                # CHOICE 6: MaxGradNorm = infinity (Removed gradient clipping!)
                opt.step()

                # CHOICE 10: Polyak Averaging with tau=0.1
                with torch.no_grad():
                    for target_param, local_param in zip(tgt.parameters(), q.parameters()):
                        target_param.data.copy_(args.tau * local_param.data + (1.0 - args.tau) * target_param.data)

            if train_done:
                break

        if ep_ret > best_return and eps < 0.4:
            best_return = ep_ret
            torch.save(q.state_dict(), args.out)
            print(f"*** New Course-Accurate Dueling Model! Return: {best_return:.1f} ***")

        if (ep + 1) % 50 == 0:
            print(f"Episode {ep+1}/{args.episodes} return={ep_ret:.1f} eps={eps_by_step(steps):.3f} replay={len(replay)}")

if __name__ == "__main__":
    main()