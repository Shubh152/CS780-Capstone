
from __future__ import annotations
import os
import argparse, random
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

def import_obelix(obelix_py: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

def binary_array_to_int(arr):
    num = 0
    for i in range(len(arr)):
        num += int(arr[i] * (2 ** (len(arr) - 1 - i)))
    return num

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

class REINFORCE():
    def __init__(self, env, seed, gamma,
                 optimizerFn,
                 optimizerLR,
                 MAX_TRAIN_EPISODES):

        self.env = env
        self.seed = seed
        self.gamma = gamma
        submission_dir = os.path.dirname(__file__)
        wpath = os.path.join(submission_dir, "reinforce_with_explore.pth")
        self.p_network = nn.Sequential(
                nn.Linear(18, 32),
                nn.ReLU(),
                nn.Linear(32,32),
                nn.ReLU(),
                nn.Linear(32, 5)
        )
        
        self.p_network.load_state_dict(torch.load(wpath, map_location="cpu"))
        self.optimizer = optimizerFn(self.p_network.parameters(), lr=optimizerLR)
        self.MAX_TRAIN_EPISODES = MAX_TRAIN_EPISODES

    def trainAgent(self):
        
        for episode in range(self.MAX_TRAIN_EPISODES):
            state = self.env.reset(seed=self.seed + episode)
            state_number = binary_array_to_int(state)
            state = torch.tensor(state, dtype=torch.float32)
            curr_reward = 0
            done = False
            rewards = []
            logProbs = []
            while not done:
                found = False
                if state_number <= 1 and not found:
                    if state_number == 0:
                        prob = random.random()
                        if prob < 0.8:
                            action = 2
                        else:
                            action = np.random.choice([0, 1, 3, 4], p=[0.25, 0.25, 0.25, 0.25])
                    elif state_number == 1:
                        prob = random.random()
                        if prob < 0.4:
                            action = np.random.choice([0, 1], p=[0.5, 0.5])
                        else:
                            action = 2

                    action_str = ACTIONS[action]
                    next_state, reward, done = self.env.step(action_str)
                    curr_reward += reward
                    state_number = binary_array_to_int(next_state)
                    next_state = torch.tensor(next_state, dtype=torch.float32)
                else:
                    found = True
                    action_probs = torch.softmax(self.p_network.forward(state),dim=-1)
                    dist = torch.distributions.Categorical(action_probs)
                    action = dist.sample()
                    log_action = dist.log_prob(action)
                    action = action.item()
                    action_str = ACTIONS[action]
                    next_state, reward, done = self.env.step(action_str)
                    curr_reward += reward
                    next_state = torch.tensor(next_state, dtype=torch.float32)
                    rewards.append(reward)
                    logProbs.append(log_action)
                    state = next_state
            
            print(f"Episode: {episode} Reward: {curr_reward}")
            if found:
                self.trainPolicyNetwork(rewards, logProbs)
        
        return self.p_network.state_dict()
    
    def getStepWiseReturn(self, rewards, gamma):
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        return returns

    def trainPolicyNetwork(self,rewards, logProbs):
        returns = self.getStepWiseReturn(rewards, self.gamma)
        returns = torch.tensor(returns, dtype=torch.float32)
        logProbs = torch.stack(logProbs)
        policyLoss = -(returns * logProbs).mean()
        self.optimizer.zero_grad()
        policyLoss.backward()
        self.optimizer.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="reinforce_with_explore_2.pth")
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)

    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--replay", type=int, default=100000)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--target_sync", type=int, default=2000)
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay_steps", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    OBELIX = import_obelix(args.obelix_py)
    gamma = args.gamma
    max_episodes = args.episodes

    env = OBELIX(
        scaling_factor=args.scaling_factor,
        arena_size=args.arena_size,
        max_steps=args.max_steps,
        wall_obstacles=args.wall_obstacles,
        difficulty=args.difficulty,
        box_speed=args.box_speed,
        seed=args.seed,
    )

    agent = REINFORCE(env, args.seed, gamma, optim.Adam, args.lr, max_episodes)
    weights = agent.trainAgent()
    torch.save(weights, args.out)


if __name__ == "__main__":
    main()
