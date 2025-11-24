import os
import torch
import time


import numpy as np
from torch import optim

class Trainer:
    def __init__(self, cfg, env, model, reward_fn=None):
        self.cfg = cfg
        self.env = env
        self.model = model
        self.reward_fn = reward_fn
        self.device = torch.device(cfg.device)
        self.model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)

    def train(self, num_episodes=100):
        for i in range(num_episodes):
            loss, total_reward = self.train_step()
            if i % 10 == 0:
                print(f"Episode {i}: Loss={loss:.4f}, Reward={total_reward:.4f}")

    def train_step(self):
        # 1. Collect Trajectory
        obs = self.env.reset()
        log_probs = []
        rewards = []
        
        done = False
        truncated = False
        while not (done or truncated):

            # Convert obs to tensor
            obs_tensor = torch.FloatTensor(obs).to(self.device)
            
            # Get action from policy
            logits = self.model(obs_tensor)
            
            # Create distribution (Simple Normal with fixed std for demo)
            dist = torch.distributions.Normal(logits, torch.ones_like(logits) * 0.1)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum()
            
            log_probs.append(log_prob)
            
            # Step env - note: environment returns (obs, done, truncated, info)
            action_np = action.detach().cpu().numpy()
            next_obs, done, truncated, info = self.env.step(action_np)
            
            # Calculate reward using the reward function
            if self.reward_fn is not None:
                reward = self.reward_fn(info['data'])
            else:
                # Fallback reward if no function provided
                reward = 0.0
            
            rewards.append(reward)
            obs = next_obs
            
            if len(rewards) > 100: # Safety break for early testing
                truncated = True

        # 2. Compute Returns
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + 0.99 * R
            returns.insert(0, R)
        returns = torch.tensor(returns).to(self.device)
        # Normalize returns
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # 3. Compute Loss
        loss = 0
        for log_prob, R in zip(log_probs, returns):
             # Policy Gradient Loss: -log_prob * return
             # We sum it up (equivalent to mean if we divided by N, but sum is standard for batch)
             loss = loss - (log_prob * R)
        
        # Placeholder to prevent crash if user hasn't implemented it
        if isinstance(loss, int):
            loss = torch.tensor(0.0, requires_grad=True).to(self.device)

        # 4. Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item(), sum(rewards)

    def save_checkpoint(self, path="logs/checkpoint.pt"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"model_state_dict": self.model.state_dict()}, path)
