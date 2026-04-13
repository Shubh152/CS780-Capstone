
from __future__ import annotations
import argparse, random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Sequence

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

def decay_step_size(initial_value, final_value, episode, max_episode, decay_type, decay_stop=None):
    
    if decay_stop is not None and episode >= decay_stop:
        return final_value

    if decay_type == "linear":
        return initial_value + (final_value - initial_value) * (episode / max_episode)

    elif decay_type == "exponential":
        return (initial_value)*((final_value / initial_value) ** (episode / max_episode))
    

def decay_epsilon(initial_value, final_value, episode, max_episode, decay_type, decay_stop=None):
    
    if decay_stop is not None and episode >= decay_stop:
      return final_value

    if decay_type == "linear":
        return initial_value + (final_value - initial_value) * (episode / max_episode)

    elif decay_type == "exponential":
        return (initial_value)*((final_value / initial_value) ** (episode / max_episode))


config = {
    "seed": 666,
    'max_episodes': 3000,
    'discount_factor': 0.99,
    'policy_name': '_',
    'policy_action': 0,
    'max_steps': 750,
    'eval_episodes': 50,
    'eval_steps' : 50,
    'environment': {
        'total_states': 262144,
        'total_actions': 5,
    },
    'step_size': {
        'initial_value': 0.05,
        'final_value': 0.01,
        'decay_type': 'linear',
        'decay_stop': None
    },
    'epsilon': {
        'initial_value': 0.5,
        'final_value': 0.01,
        'decay_type': 'linear',
        'decay_stop': None
    },
}

def binary_array_to_int(arr):
    num = 0
    for i in range(len(arr)):
        num += int(arr[i] * (2 ** (len(arr) - 1 - i)))
    return num

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="weights.pth")
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=config["seed"])
    ap.add_argument("--max_steps", type=int, default=config["max_steps"])

    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    OBELIX = import_obelix(args.obelix_py)
    gamma = config['discount_factor']

    Q = np.zeros((config['environment']['total_states'], config['environment']['total_actions']))
    max_steps = config["max_steps"]
    step_size = config["step_size"]
    epsilon_config = config["epsilon"]
    max_episodes = config['max_episodes']
    discount_factor = config['discount_factor']
    total_states = config['environment']['total_states']
    total_actions = config['environment']['total_actions']
    trace = "replace"
    Lambda = 0.9

    for e in range(max_episodes):
      
      env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            wall_obstacles=args.wall_obstacles,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
            seed=args.seed + e,
        )
      E = np.zeros((total_states, total_actions))
      alpha = decay_step_size(step_size["initial_value"],step_size["final_value"],e,max_episodes,step_size["decay_type"],step_size["decay_stop"])
      epsilon = decay_epsilon(epsilon_config["initial_value"],epsilon_config["final_value"],e,max_episodes,epsilon_config["decay_type"],epsilon_config["decay_stop"])
      obs = env.reset(seed=(config["seed"]+e))
      state = binary_array_to_int(obs)

      curr_state = state
      done = False
      step = 0
      prob = np.random.random()
      if prob > epsilon:
        action = np.argmax(Q[curr_state])
      else:
        action = np.random.randint(config['environment']['total_actions'])
      total_reward = 0
      while not done and step < max_steps:
        action_key = ACTIONS[action]
        obs, reward, done = env.step(action_key)
        next_state = binary_array_to_int(obs)
        if next_state%2 == 1:
           reward += -1000
        prob = np.random.random()
        if prob > epsilon:
          next_action = np.argmax(Q[next_state])
        else:
          next_action = np.random.choice([0,1,2,3,4], p=[0.15,0.15,0.4,0.15,0.15])

        is_greedy = (Q[next_state][next_action] == np.max(Q[next_state]))

        total_reward += reward
        td_target = reward
        if not done:
          td_target += discount_factor*np.max(Q[next_state])

        td_error = td_target - Q[curr_state][action]
        
        if trace == "replace":
          E = np.clip(E,0,1)

        E[curr_state][action] += 1
        Q += alpha*td_error*E

        if is_greedy:
          E *= discount_factor*Lambda
        else:
          E = np.zeros((total_states, total_actions))

        curr_state = next_state
        action = next_action
        step += 1

      print(f"Episode {e+1}/{max_episodes}, Initial State: {state}, Total Reward: {total_reward:.2f}")
      curr_policy = np.argmax(Q,axis=1)

    np.save("policy_q_lambda_wall.npy", curr_policy)
    print("Saved:", "policy_q_lambda_wall.npy")

if __name__ == "__main__":
    main()
  
