import pytest
import os
from unittest.mock import Mock, patch
import sys

# Add the src directory to the path to import modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.envs.mujoco_wrapper import MujocoWrapper, MujocoConfig


class TestMujocoWrapper:
    def test_initialization_with_valid_path(self):
        # Create a mock config with a valid model path
        mock_cfg = MujocoConfig(
            model_path="mujoco/scene_left.xml",
            timestep=0.002
        )
        
        # Mock the mujoco module and file existence
        with patch('src.envs.mujoco_wrapper.mujoco') as mock_mujoco, \
             patch('os.path.exists', return_value=True):
            
            # Mock the MjModel and MjData
            mock_model = Mock()
            mock_data = Mock()
            mock_mujoco.MjModel.from_xml_path.return_value = mock_model
            mock_mujoco.MjData.return_value = mock_data
            
            # Initialize the wrapper
            wrapper = MujocoWrapper(mock_cfg)
            
            # Assertions
            assert wrapper.cfg == mock_cfg
            assert wrapper.model == mock_model
            assert wrapper.data == mock_data
            mock_mujoco.MjModel.from_xml_path.assert_called_once_with(mock_cfg.model_path)
            mock_mujoco.MjData.assert_called_once_with(mock_model)
            assert mock_model.opt.timestep == mock_cfg.timestep

    def test_initialization_with_invalid_path(self):
        # Create a mock config with an invalid model path
        mock_cfg = MujocoConfig(
            model_path="invalid/path.xml",
            timestep=0.002
        )
        
        # Mock file existence to return False
        with patch('os.path.exists', return_value=False):
            with pytest.raises(FileNotFoundError):
                MujocoWrapper(mock_cfg)

    def test_reset(self):
        mock_cfg = MujocoConfig(
            model_path="mujoco/scene_left.xml",
            timestep=0.002
        )
        
        with patch('src.envs.mujoco_wrapper.mujoco') as mock_mujoco, \
             patch('os.path.exists', return_value=True):
            
            mock_model = Mock()
            mock_data = Mock()
            mock_mujoco.MjModel.from_xml_path.return_value = mock_model
            mock_mujoco.MjData.return_value = mock_data
            
            wrapper = MujocoWrapper(mock_cfg)
            
            # Mock the _get_obs method to return a specific observation
            expected_obs = [1.0, 2.0, 3.0]
            wrapper._get_obs = Mock(return_value=expected_obs)
            
            obs = wrapper.reset()
            
            # Check that mujoco.mj_resetData was called
            mock_mujoco.mj_resetData.assert_called_once_with(mock_model, mock_data)
            wrapper._get_obs.assert_called_once()
            assert obs == expected_obs

    def test_step(self):
        mock_cfg = MujocoConfig(
            model_path="mujoco/scene_left.xml",
            timestep=0.002
        )
        
        with patch('src.envs.mujoco_wrapper.mujoco') as mock_mujoco, \
             patch('os.path.exists', return_value=True):
            
            mock_model = Mock()
            mock_data = Mock()
            mock_mujoco.MjModel.from_xml_path.return_value = mock_model
            mock_mujoco.MjData.return_value = mock_data
            
            wrapper = MujocoWrapper(mock_cfg)
            
            # Mock the necessary methods
            wrapper._get_obs = Mock(return_value=[1.0, 2.0, 3.0])
            wrapper._get_reward = Mock(return_value=1.0)
            
            action = [0.1, 0.2, 0.3]
            obs, reward, done, info = wrapper.step(action)
            
            # Check that mujoco.mj_step was called
            mock_mujoco.mj_step.assert_called_once_with(mock_model, mock_data)
            wrapper._get_obs.assert_called_once()
            wrapper._get_reward.assert_called_once()
            
            assert obs == [1.0, 2.0, 3.0]
            assert reward == 1.0
            assert done is False
            assert info == {}

    def test_close(self):
        mock_cfg = MujocoConfig(
            model_path="mujoco/scene_left.xml",
            timestep=0.002
        )
        
        with patch('src.envs.mujoco_wrapper.mujoco') as mock_mujoco, \
             patch('os.path.exists', return_value=True):
            
            mock_model = Mock()
            mock_data = Mock()
            mock_mujoco.MjModel.from_xml_path.return_value = mock_model
            mock_mujoco.MjData.return_value = mock_data
            
            wrapper = MujocoWrapper(mock_cfg)
            
            # The close method doesn't do anything in the current implementation
            # This test ensures it can be called without errors
            wrapper.close()
