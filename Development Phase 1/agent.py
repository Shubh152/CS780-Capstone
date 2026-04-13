import os
import numpy as np

ACTIONS = ("L45", "L22", "FW", "R22", "R45")

_POLICY = None

def _load_once():
    """Load the trained policy array."""
    global _POLICY
    if _POLICY is not None:
        return

    # Locate policy.npy relative to this file
    base_dir = os.path.dirname(__file__)
    path = os.path.join(base_dir, "policy_q_lambda.npy")
    
    if os.path.exists(path):
        _POLICY = np.load(path)
    else:
        # Fallback to random if no policy found
        _POLICY = None

def obs_to_state(obs: np.ndarray) -> int:
    """Converts 18-bit observation vector to a discrete integer state ID."""
    state = 0
    for bit in obs:
        state = (state << 1) | int(bit)
    return state

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    """Choose action based on the loaded Q Learning policy."""
    _load_once()
    
    if _POLICY is None:
        return ACTIONS[int(rng.choice(len(ACTIONS)))]
    
    state = obs_to_state(obs)
    action_idx = _POLICY[state]
    
    return ACTIONS[action_idx]
