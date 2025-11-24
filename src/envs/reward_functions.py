import numpy as np


def distance_reward(env_data, target_body="cube", palm_body="left_palm"):
    """Calculate reward based on distance between palm and target body."""
    try:
        palm_pos = env_data.body(palm_body).xpos
        target_pos = env_data.body(target_body).xpos
        
        distance = np.linalg.norm(palm_pos - target_pos)
        reward = -distance  # Negative distance as reward
        
        # Bonus for lifting
        if target_pos[2] > 0.05:
            reward += 1.0
            
        return reward
    except KeyError:
        # Fallback if bodies don't exist
        return 0.0


def palm_position_reward(env_data, palm_body="left_palm"):
    """Simple reward based on palm position distance from origin."""
    try:
        palm_pos = env_data.body(palm_body).xpos
        return -np.linalg.norm(palm_pos)
    except KeyError:
        return 0.0
