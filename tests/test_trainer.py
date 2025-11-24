import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, patch
import sys
import os

# Add the src directory to the path to import modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from trainers.trainer import Trainer
from src.envs.mujoco_wrapper import MujocoWrapper, MujocoConfig
from src.models.policy import SimplePolicy


class TestTrainer:
    def test_initialization(self):
        # Mock configuration
        mock_cfg = Mock()
        mock_cfg.device = 'cpu'
        
        # Mock environment
        mock_env = Mock()
        
        # Create a simple model
        model = SimplePolicy(obs_dim=10, action_dim=5)
        
        # Initialize trainer
        trainer = Trainer(mock_cfg, mock_env, model)
        
        # Assertions
        assert trainer.cfg == mock_cfg
        assert trainer.env == mock_env
        assert trainer.model == model
        assert trainer.device == torch.device('cpu')
        assert isinstance(trainer.optimizer, torch.optim.Adam)
