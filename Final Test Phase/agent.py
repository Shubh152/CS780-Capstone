import torch
import os
import random
import numpy as np
import torch
import torch.nn as nn

ACTIONS = ("L45", "L22", "FW", "R22", "R45")

_MODEL = None  # stores the loaded model
_FOUND = False  # flag to indicate if the heuristic exploration has been used

def _load_once():
    """Load the trained model and weights."""
    global _MODEL
    
    if _MODEL is not None:
        return

    global _FOUND
    submission_dir = os.path.dirname(__file__)
    wpath = os.path.join(submission_dir, "reinforce_RLHF_TrajCritic.pth")

    model = nn.Sequential(
                nn.Linear(18, 32),
                nn.ReLU(),
                nn.Linear(32, 32),
                nn.ReLU(),
                nn.Linear(32, 5)
        )
    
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
        logits = _MODEL(x)

    action = logits.argmax(dim=-1)

    return ACTIONS[action.item()]
