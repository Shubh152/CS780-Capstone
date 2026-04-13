from __future__ import annotations
import argparse, random
from typing import Sequence
import copy
        
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

def import_obelix(obelix_py: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

class RewardModel(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2), 
            nn.Linear(64, 32),
            nn.Linear(32, 1)  
        )

    def forward(self, states):
        rewards = self.net(states)
        return rewards.sum(dim=1)
    
class TrajectoryCritic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, states):
        rewards = self.net(states)
        return rewards.sum(dim=1)


reward_model = RewardModel(state_dim=18)  
reward_model.load_state_dict(torch.load("reward_model.pt"))
reward_model.to(device)
reward_model.eval()

class REINFORCE():
    def __init__(self, env, seed, gamma,
                 optimizerFn,
                 optimizerLR,
                 MAX_TRAIN_EPISODES):

        self.env = env
        self.seed = seed
        self.gamma = gamma
        
        self.p_network = nn.Sequential(
                nn.Linear(18, 32),
                nn.ReLU(),
                nn.Linear(32, 32),
                nn.ReLU(),
                nn.Linear(32, 5)
        )

        self.optimizer = optimizerFn(self.p_network.parameters(), lr=optimizerLR)
        self.MAX_TRAIN_EPISODES = MAX_TRAIN_EPISODES
        self.ref_policy = copy.deepcopy(self.p_network)
        self.ref_policy.eval()
        self.p_network = self.p_network.to(device)
        self.ref_policy = self.ref_policy.to(device)

        self.traj_critic = TrajectoryCritic(18).to(device)
        self.critic_optimizer = torch.optim.Adam(self.traj_critic.parameters(), lr=1e-3)



    def trainAgent(self):
        
        for episode in range(self.MAX_TRAIN_EPISODES):
            state = self.env.reset(seed=self.seed + episode)
            state = torch.tensor(state, dtype=torch.float32, device=device)
            done = False
            rewards = []
            logProbs = []
            entropies = []
            episode_reward = 0
            trajectory = []
            ref_logProbs = []
            critic_states = []
            rm_scores = []
            env_rewards = []
            prev_score = 0.0
            while not done:

                action_probs = torch.softmax(self.p_network.forward(state),dim=-1)
                dist = torch.distributions.Categorical(action_probs)
                action = dist.sample()
                log_action = dist.log_prob(action)
                entropy = dist.entropy()

                with torch.no_grad():

                    ref_probs = torch.softmax(self.ref_policy(state), dim=-1)
                    ref_dist = torch.distributions.Categorical(ref_probs)
                    ref_log_prob = ref_dist.log_prob(action)

                action = action.item()
                action_str = ACTIONS[action]
                next_state, reward, done = self.env.step(action_str)
                episode_reward += reward
                trajectory.append(state.tolist())

                traj_tensor = torch.tensor(trajectory, dtype=torch.float32, device=device).unsqueeze(0)

                with torch.no_grad():
                    curr_score = reward_model(traj_tensor).item()

                with torch.no_grad():
                    critic_score = self.traj_critic(traj_tensor).item()

                delta_reward = (curr_score - prev_score)
                prev_score = curr_score

                next_state = torch.tensor(next_state, dtype=torch.float32, device=device)
                lambda_ = 0.5
                modified_reward = delta_reward + lambda_ * critic_score
                rewards.append(modified_reward)
                logProbs.append(log_action)
                entropies.append(entropy)
                critic_states.append(traj_tensor.squeeze(0))
                rm_scores.append(curr_score)
                env_rewards.append(reward)
                ref_logProbs.append(ref_log_prob)
                state = next_state
            
            print(f"Episode {episode}: Total Human Reward = {sum(rewards)} Total Env Reward = {episode_reward}")
            self.trainPolicyNetwork(rewards, logProbs, entropies, ref_logProbs)
            self.trainTrajectoryCritic(critic_states, rm_scores, env_rewards)
        
        return self.p_network.state_dict()
    
        
    def trainTrajectoryCritic(self, trajectories, rm_scores, env_rewards):

        traj_batch = torch.stack(trajectories)

        rm_scores = torch.tensor(rm_scores, dtype=torch.float32, device=device)
        env_rewards = torch.tensor(env_rewards, dtype=torch.float32, device=device)

        target = env_rewards - rm_scores
        target = (target - target.mean()) / (target.std() + 1e-8)
        preds = self.traj_critic(traj_batch).squeeze()
        loss = nn.MSELoss(preds, target)
        self.critic_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.traj_critic.parameters(), 1.0)
        self.critic_optimizer.step()

        print(f"Trajectory Critic Loss: {loss.item()}")


    def getStepWiseReturn(self, rewards, gamma):
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        return returns

    def trainPolicyNetwork(self, rewards, logProbs, entropies, ref_logProbs):
        returns = self.getStepWiseReturn(rewards, self.gamma)
        returns = torch.tensor(returns, dtype=torch.float32, device=device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        logProbs = torch.stack(logProbs)
        entropies = torch.stack(entropies)
        ref_logProbs = torch.stack(ref_logProbs)

        policy_loss = -(returns * logProbs).mean()
        entropy_coeff = 0.01
        entropy_bonus = entropies.mean()
        kl = (logProbs - ref_logProbs).mean()
        kl_coeff = 0.0
        loss = policy_loss - entropy_coeff * entropy_bonus + kl_coeff * kl
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.p_network.parameters(), 1.0)
        self.optimizer.step()

try:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="reinforce_RLHF_TrajCritic.pth")
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--difficulty", type=int, default=3)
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

except KeyboardInterrupt:
    print("Training interrupted. Saving current model...")
    torch.save(agent.p_network.state_dict(), args.out)

