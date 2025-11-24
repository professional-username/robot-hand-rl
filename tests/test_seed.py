import pytest
import torch
import numpy as np
import random
import sys
import os

# Add the src directory to the path to import modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.seed import set_seed


class TestSeed:
    def test_set_seed(self):
        # Set a specific seed
        seed = 42
        set_seed(seed)
        
        # Check if the seed was set for various libraries
        # Note: This test may be flaky if other tests interfere with the global state
        # In practice, it's better to check if the random number generation is deterministic
        
        # Generate some random numbers to verify
        torch_rand1 = torch.rand(1)
        np_rand1 = np.random.rand(1)
        python_rand1 = random.random()
        
        # Reset the seed and generate again
        set_seed(seed)
        torch_rand2 = torch.rand(1)
        np_rand2 = np.random.rand(1)
        python_rand2 = random.random()
        
        # They should be equal
        assert torch.allclose(torch_rand1, torch_rand2)
        assert np.allclose(np_rand1, np_rand2)
        assert python_rand1 == python_rand2
