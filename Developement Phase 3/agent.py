import torch
import os
import random
import numpy as np
import torch
import torch.nn as nn

ACTIONS = ("L45", "L22", "FW", "R22", "R45")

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
        value = self.critic(x).squeeze(-1)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


_MODEL = None  # stores the loaded model
_FOUND = False  # flag to indicate if the heuristic exploration has been used

def _load_once():
    """Load the trained model and weights."""
    global _MODEL
    
    if _MODEL is not None:
        return

    global _FOUND
    submission_dir = os.path.dirname(__file__)
    wpath = os.path.join(submission_dir, "ppo_agent.pth")

    model = PPOAgent(obs_dim=18, act_dim=5)
    
    model.load_state_dict(torch.load(wpath, map_location="cpu"))
    model.eval()

    _MODEL = model
    _FOUND = False


def binary_array_to_int(arr):
    num = 0
    for i in range(len(arr)):
        num += int(arr[i] * (2 ** (len(arr) - 1 - i)))
    return num

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    """Use the trained model to choose the best action."""
    _load_once()
    global _MODEL, _FOUND
    x = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        action, log_prob, entropy, value = _MODEL.get_action_and_value(x)

    return ACTIONS[action.item()]
    action = action.item()


    return ACTIONS[action]
