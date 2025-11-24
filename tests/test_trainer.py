import pytest
import torch
from unittest.mock import Mock, patch
import sys
import os

# Add the src directory to the path to import modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.trainers.trainer import Trainer


class TestTrainer:
    def test_initialization(self):
        # Mock configuration
        mock_cfg = Mock()
        mock_cfg.device = 'cpu'
        
        # Mock environment and model
        mock_env = Mock()
        mock_model = Mock()
        
        trainer = Trainer(mock_cfg, mock_env, mock_model)
        
        assert trainer.cfg == mock_cfg
        assert trainer.env == mock_env
        assert trainer.model == mock_model
        assert trainer.device == torch.device('cpu')
        mock_model.to.assert_called_once_with(torch.device('cpu'))

    def test_train_step(self):
        mock_cfg = Mock()
        mock_cfg.device = 'cpu'
        
        mock_env = Mock()
        mock_env.reset.return_value = torch.tensor([1.0, 2.0, 3.0])
        mock_env.step.return_value = (torch.tensor([1.1, 2.1, 3.1]), 1.0, False, {})
        
        mock_model = Mock()
        mock_model.return_value = torch.tensor([0.1, 0.2, 0.3])
        
        trainer = Trainer(mock_cfg, mock_env, mock_model)
        
        # Mock the optimizer
        mock_optimizer = Mock()
        trainer.optimizer = mock_optimizer
        
        loss = trainer.train_step()
        
        # Verify interactions
        mock_env.reset.assert_called_once()
        mock_model.assert_called_once()
        mock_env.step.assert_called_once()
        mock_optimizer.zero_grad.assert_called_once()
        # Since loss.backward() and optimizer.step() are called, but loss is a mock
        # We need to ensure they're called
        
        # The exact assertions depend on the implementation of train_step
        # We'll need to adjust based on the actual implementation
        
    def test_save_checkpoint(self):
        mock_cfg = Mock()
        mock_cfg.device = 'cpu'
        mock_env = Mock()
        mock_model = Mock()
        mock_model.state_dict.return_value = {'weights': 'mock_weights'}
        
        trainer = Trainer(mock_cfg, mock_env, mock_model)
        
        # Mock torch.save
        with patch('src.trainers.trainer.torch.save') as mock_save:
            trainer.save_checkpoint('test_checkpoint.pt')
            
            mock_save.assert_called_once()
            # Check that the state dict was included in the save call
            call_args = mock_save.call_args[0]
            assert 'model_state_dict' in call_args[1]
            assert call_args[1]['model_state_dict'] == {'weights': 'mock_weights'}
            assert call_args[0] == 'test_checkpoint.pt'
