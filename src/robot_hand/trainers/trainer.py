import os
import torch


class Trainer:
    def __init__(self, cfg, env, model):
        self.cfg = cfg
        self.env = env
        self.model = model
        self.device = torch.device(cfg.device)
        self.model.to(self.device)

    def save_checkpoint(self, path="logs/checkpoint.pt"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"model_state_dict": self.model.state_dict()}, path)
