import pytest
import numpy as np
import os
from src.envs.mujoco_wrapper import MujocoWrapper, MujocoConfig


class TestMujocoWrapper:
    def test_initialization_with_valid_path(self):
        config = MujocoConfig(model_path="mujoco/scene_left.xml")
        env = MujocoWrapper(config)
        assert env.model is not None
        assert env.data is not None
        env.close()

    def test_initialization_with_invalid_path(self):
        config = MujocoConfig(model_path="invalid_path.xml")
        with pytest.raises(FileNotFoundError):
            MujocoWrapper(config)

    def test_reset(self):
        config = MujocoConfig(model_path="mujoco/scene_left.xml")
        env = MujocoWrapper(config)
        obs = env.reset()
        assert obs is not None
        env.close()

    def test_step_without_render(self):
        config = MujocoConfig(model_path="mujoco/scene_left.xml", render=False)
        env = MujocoWrapper(config)
        env.reset()
        # Create a zero action
        action = np.zeros(env.model.nu)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs is not None
        assert isinstance(reward, (int, float))
        assert terminated is False
        assert truncated is False
        assert isinstance(info, dict)
        env.close()

    def test_step_with_render(self):
        # Skip if running in a headless environment (like CI)
        if os.environ.get('DISPLAY') is None:
            pytest.skip("Skipping test that requires a display")
        
        config = MujocoConfig(model_path="mujoco/scene_left.xml", render=True)
        env = MujocoWrapper(config)
        env.reset()
        action = np.zeros(env.model.nu)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs is not None
        assert isinstance(reward, (int, float))
        env.close()

    def test_get_obs_with_sensors(self):
        config = MujocoConfig(model_path="mujoco/scene_left.xml")
        env = MujocoWrapper(config)
        env.reset()
        obs = env._get_obs()
        # Check if observation is a numpy array (since sensors are present)
        # or a dictionary (fallback)
        assert obs is not None
        # The type depends on whether the model has sensors
        if env.model.nsensor > 0:
            assert isinstance(obs, np.ndarray)
        else:
            assert isinstance(obs, dict)
        env.close()

    def test_reward_calculation(self):
        config = MujocoConfig(model_path="mujoco/scene_left.xml")
        env = MujocoWrapper(config)
        env.reset()
        reward = env._get_reward()
        # Reward should be a number
        assert isinstance(reward, (int, float))
        env.close()

    def test_close_method(self):
        # Skip if running in a headless environment
        if os.environ.get('DISPLAY') is None:
            pytest.skip("Skipping test that requires a display")
            
        config = MujocoConfig(model_path="mujoco/scene_left.xml", render=True)
        env = MujocoWrapper(config)
        # Open the viewer by taking a step
        env.reset()
        action = np.zeros(env.model.nu)
        env.step(action)
        # Now close
        env.close()
        assert env.viewer is None
