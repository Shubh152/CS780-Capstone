import argparse
from collections.abc import Sequence
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
import numpy as np

ppo_learning_rate = 3e-4
ppo_seed = 42
ppo_total_timesteps = 200_000_0
ppo_num_workers = 6
ppo_num_steps = 1000
ppo_gamma = 0.99
ppo_gae_lambda = 0.95
ppo_update_epochs = 4
ppo_num_minibatches = 4
ppo_clip_coef = 0.2
ppo_clip_vloss = True
ppo_ent_coef = 0.01
ppo_vf_coef = 0.5
ppo_max_grad_norm = 0.5
ppo_norm_adv = True

obs_dim = 18
act_dim = 5


ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

def import_obelix(obelix_py: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=666)
ap.add_argument("--obelix_py", type=str, required=True)
ap.add_argument("--out", type=str, default="ppo_agent_3.pth")
ap.add_argument("--difficulty", type=int, default=3)
ap.add_argument("--wall_obstacles", action="store_true")
ap.add_argument("--box_speed", type=int, default=2)
ap.add_argument("--max_steps", type=int, default=1000)
ap.add_argument("--scaling_factor", type=int, default=5)
ap.add_argument("--arena_size", type=int, default=500)
args = ap.parse_args()


class RewardModel(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, 1)
        )

    def forward(self, states):
        rewards = self.net(states) 
        return rewards.sum(dim=1) 


reward_model = RewardModel(state_dim=18)
reward_model.load_state_dict(torch.load("reward_model.pt"))
reward_model.eval() 

class PPOAgent(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, act_dim)
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        value = self.critic(x)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value

def ppo_worker(worker_id, global_agent, args, queue, num_steps, gamma, gae_lambda):
    torch.manual_seed(ppo_seed + worker_id)
    OBELIX = import_obelix(args.obelix_py)
    env = OBELIX(
              scaling_factor=args.scaling_factor,
              arena_size=args.arena_size,
              max_steps=args.max_steps,
              wall_obstacles=args.wall_obstacles,
              difficulty=args.difficulty,
              box_speed=args.box_speed,
              seed=ppo_seed + worker_id,
          )
    done = False
    random_seed = 0
    while True:
        random_seed += 1
        obs = env.reset(seed=ppo_seed*worker_id + random_seed)
        states, actions, rewards, dones, log_probs, values = [], [], [], [], [], []
        for step in range(num_steps):
            state_tensor = torch.tensor(obs, dtype=torch.float32)
            action, log_prob, entropy, value = global_agent.get_action_and_value(state_tensor.unsqueeze(0))
            next_obs, reward, done = env.step(ACTIONS[action.item()])
            
            with torch.no_grad():
                state_tensor = torch.tensor(next_obs, dtype=torch.float32).unsqueeze(0) 
                reward = reward_model(state_tensor).item()

            states.append(obs)
            actions.append(action.item())
            rewards.append(reward)
            dones.append(done)
            log_probs.append(log_prob.item())
            values.append(value.item())

            obs = next_obs
            if done:
                random_seed += 1
                obs = env.reset(seed=ppo_seed*worker_id + random_seed)
                done = False

        queue.put((states, actions, rewards, dones, log_probs, values))


def compute_gae(rewards, values, dones, gamma, lam):
    values = values + [0]
    gae = 0
    returns = []
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * values[step + 1] * (1 - dones[step]) - values[step]
        gae = delta + gamma * lam * (1 - dones[step]) * gae
        returns.insert(0, gae + values[step])
    return returns

def train_ppo(args, total_timesteps=ppo_total_timesteps,
                                      num_workers=ppo_num_workers, num_steps=ppo_num_steps,
                                      gamma=ppo_gamma, gae_lambda=ppo_gae_lambda,
                                      lr=ppo_learning_rate, clip_coef=ppo_clip_coef,
                                      update_epochs=ppo_update_epochs, num_minibatches=ppo_num_minibatches,
                                      ent_coef=ppo_ent_coef, vf_coef=ppo_vf_coef,
                                      max_grad_norm=ppo_max_grad_norm, seed=ppo_seed):
    try:
    
      global_agent = PPOAgent(obs_dim, act_dim)
      global_agent.load_state_dict(torch.load("ppo_agent_2.pth"))
      optimizer = optim.Adam(global_agent.parameters(), lr=lr)

      ctx = mp.get_context("spawn")
      rollout_queue = ctx.Queue()
      workers = []

      for i in range(num_workers):
          p = ctx.Process(target=ppo_worker, args=(i, global_agent, args, rollout_queue,
                                                  num_steps, gamma, gae_lambda))
          p.start()
          workers.append(p)

      total_steps = 0
      while total_steps < total_timesteps:
          rollout_batches = [rollout_queue.get() for _ in range(num_workers)]

          states, actions, rewards, dones, old_log_probs, values = [], [], [], [], [], []
          for batch in rollout_batches:
              s, a, r, d, lp, v = batch
              states.extend(s)
              actions.extend(a)
              rewards.extend(r)
              dones.extend(d)
              old_log_probs.extend(lp)
              values.extend(v)

          states = torch.tensor(states, dtype=torch.float32)
          actions = torch.tensor(actions)
          old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32)
          values = torch.tensor(values, dtype=torch.float32)
          returns = torch.tensor(compute_gae(rewards, values.tolist(), dones, gamma, gae_lambda))
          advantages = returns - values
          if ppo_norm_adv:
              advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

          batch_size = len(states)
          minibatch_size = batch_size // num_minibatches
          for _ in range(update_epochs):
              perm = torch.randperm(batch_size)
              for start in range(0, batch_size, minibatch_size):
                  idx = perm[start:start + minibatch_size]
                  mb_states = states[idx]
                  mb_actions = actions[idx]
                  mb_old_log_probs = old_log_probs[idx]
                  mb_advantages = advantages[idx]
                  mb_returns = returns[idx]

                  _, log_prob, entropy, value = global_agent.get_action_and_value(mb_states, mb_actions)
                  ratio = torch.exp(log_prob - mb_old_log_probs)
                  surr1 = ratio * mb_advantages
                  surr2 = torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef) * mb_advantages
                  policy_loss = -torch.min(surr1, surr2).mean()
                  value_loss = ((value - mb_returns) ** 2).mean()
                  if ppo_clip_vloss:
                      value_clipped = values[idx] + torch.clamp(value - values[idx], -clip_coef, clip_coef)
                      value_loss = torch.max((value - mb_returns)**2, (value_clipped - mb_returns)**2).mean()
                  loss = policy_loss + vf_coef * value_loss - ent_coef * entropy.mean()

                  optimizer.zero_grad()
                  loss.backward()
                  nn.utils.clip_grad_norm_(global_agent.parameters(), max_grad_norm)
                  optimizer.step()

          total_steps += num_workers * num_steps
          print(f"Total steps: {total_steps}")

      for p in workers:
          p.terminate()
          p.join()

      return global_agent
    except KeyboardInterrupt:
        print("Training interrupted. Terminating workers...")
        for p in workers:
            p.terminate()
            p.join()
        return global_agent

if __name__ == "__main__":
  try:
      trained_agent = train_ppo(args, total_timesteps=ppo_total_timesteps,
                                        num_workers=ppo_num_workers, num_steps=ppo_num_steps,
                                        gamma=ppo_gamma, gae_lambda=ppo_gae_lambda,
                                        lr=ppo_learning_rate, clip_coef=ppo_clip_coef,
                                        update_epochs=ppo_update_epochs, num_minibatches=ppo_num_minibatches,
                                        ent_coef=ppo_ent_coef, vf_coef=ppo_vf_coef,
                                        max_grad_norm=ppo_max_grad_norm, seed=ppo_seed)
      torch.save(trained_agent.state_dict(), args.out)

  except KeyboardInterrupt:
          print("Training interrupted. Saving current model...")
          torch.save(trained_agent.state_dict(), args.out)
    
