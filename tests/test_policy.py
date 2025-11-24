import torch
import pytest
from src.robot_hand.models.policy import SimplePolicy


class TestSimplePolicy:
    def test_initialization(self):
        obs_dim = 10
        action_dim = 5
        policy = SimplePolicy(obs_dim, action_dim)
        
        assert policy.net is not None
        assert isinstance(policy.net, torch.nn.Sequential)
    
    def test_forward_pass(self):
        obs_dim = 10
        action_dim = 5
        batch_size = 32
        policy = SimplePolicy(obs_dim, action_dim)
        
        # Test single observation
        x = torch.randn(obs_dim)
        output = policy(x)
        assert output.shape == (action_dim,)
        
        # Test batch of observations
        x_batch = torch.randn(batch_size, obs_dim)
        output_batch = policy(x_batch)
        assert output_batch.shape == (batch_size, action_dim)
    
    def test_device_placement(self):
        obs_dim = 10
        action_dim = 5
        policy = SimplePolicy(obs_dim, action_dim)
        
        # Test CPU
        x = torch.randn(obs_dim)
        output_cpu = policy(x)
        assert output_cpu.device == torch.device('cpu')
        
        # Test GPU if available
        if torch.cuda.is_available():
            policy = policy.to('cuda')
            x = x.to('cuda')
            output_gpu = policy(x)
            assert output_gpu.device == torch.device('cuda')
