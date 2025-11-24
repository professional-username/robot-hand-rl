import os
from omegaconf import OmegaConf
import hydra
from hydra.core.config_store import ConfigStore
from dataclasses import dataclass

from robot_hand.envs.mujoco_wrapper import MujocoWrapper, MujocoConfig
from robot_hand.models.policy import SimplePolicy
from robot_hand.trainers.trainer import Trainer
from robot_hand.utils.seed import set_seed

import wandb
import numpy as np
import time


@hydra.main(version_base=None, config_path="../../../configs", config_name="config")
def main(cfg):
    print("\n\n---")
    print(cfg)
    print("---\n\n")

    # set seed
    set_seed(cfg.seed)

    # instantiate mujoco cfg
    env_cfg = cfg.env
    muj_cfg = MujocoConfig(
        model_path=env_cfg.mujoco.model_path,
        render=env_cfg.mujoco.render,
        timestep=env_cfg.mujoco.timestep,
        frame_skip=env_cfg.mujoco.frame_skip,
    )

    env = MujocoWrapper(muj_cfg)

    # minimal dims - replace with real sizes
    obs = env.reset()
    if isinstance(obs, dict):
        obs_dim = obs["qpos"].shape[0] + obs["qvel"].shape[0]
    else:
        obs_dim = obs.shape[0]
        
    action_dim = env.data.ctrl.shape[0]

    model = SimplePolicy(obs_dim, action_dim)

    # init wandb
    # wandb_cfg = cfg.wandb.config
    # wandb.init(
    #     project=wandb_cfg.project,
    #     group=wandb_cfg.group,
    #     config=OmegaConf.to_container(cfg, resolve=True),
    # )

    trainer = Trainer(cfg, env, model)
    
    print("Starting training...")
    trainer.train(num_episodes=500)

    trainer.save_checkpoint(path=os.path.join("logs", "init_checkpoint.pt"))

    env.close()
    # wandb.finish()


if __name__ == "__main__":
    main()
