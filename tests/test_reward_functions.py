import pytest
import numpy as np
from src.envs.reward_functions import distance_reward, palm_position_reward
from src.envs.mujoco_wrapper import MujocoWrapper, MujocoConfig


class TestRewardFunctions:
    def test_distance_reward_with_valid_bodies(self):
        # Create an environment to get real data
        config = MujocoConfig(model_path="mujoco/scene_left.xml")
        env = MujocoWrapper(config)
        env.reset()
        
        # Test the reward function
        reward = distance_reward(env.data)
        assert isinstance(reward, (int, float))
        env.close()

    def test_palm_position_reward(self):
        config = MujocoConfig(model_path="mujoco/scene_left.xml")
        env = MujocoWrapper(config)
        env.reset()
        
        reward = palm_position_reward(env.data)
        assert isinstance(reward, (int, float))
        env.close()

    def test_distance_reward_with_invalid_target_body(self):
        config = MujocoConfig(model_path="mujoco/scene_left.xml")
        env = MujocoWrapper(config)
        env.reset()
        
        # Use an invalid target body name
        reward = distance_reward(env.data, target_body="nonexistent_body")
        assert reward == 0.0
        env.close()

    def test_palm_position_reward_with_invalid_palm_body(self):
        config = MujocoConfig(model_path="mujoco/scene_left.xml")
        env = MujocoWrapper(config)
        env.reset()
        
        reward = palm_position_reward(env.data, palm_body="nonexistent_body")
        assert reward == 0.0
        env.close()
