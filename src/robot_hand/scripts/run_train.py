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


@hydra.main(version_base=None, config_path="../../../configs", config_name="config")
def main(cfg):
    print("\n\n---")
    print(cfg)
    print("---\n\n")
    # set seed
    set_seed(cfg.seed)

    # instantiate mujoco cfg
    muj_cfg = MujocoConfig(
        model_path=cfg.mujoco.model_path,
        render=cfg.mujoco.render,
        timestep=cfg.mujoco.timestep,
        frame_skip=cfg.mujoco.frame_skip,
    )

    env = MujocoWrapper(muj_cfg)

    # minimal dims - replace with real sizes
    obs = env.reset()
    obs_dim = obs["qpos"].shape[0] + obs["qvel"].shape[0]
    action_dim = env.sim.data.ctrl.shape[0]

    model = SimplePolicy(obs_dim, action_dim)

    # init wandb
    wandb.init(
        project=cfg.wandb.project,
        group=cfg.wandb.group,
        config=OmegaConf.to_container(cfg, resolve=True),
    )

    trainer = Trainer(cfg, env, model)

    # quick sanity run
    sample_action = env.sim.data.ctrl.copy()
    env.step(sample_action)

    trainer.save_checkpoint(path=os.path.join("logs", "init_checkpoint.pt"))

    env.close()
    wandb.finish()


if __name__ == "__main__":
    main()
