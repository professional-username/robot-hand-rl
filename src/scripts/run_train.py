import os
import logging
from typing import Tuple
from omegaconf import DictConfig
import hydra
from hydra.core.config_store import ConfigStore
from dataclasses import dataclass

from robot_hand.envs.mujoco_wrapper import MujocoWrapper, MujocoConfig
from robot_hand.models.policy import SimplePolicy
from robot_hand.trainers.trainer import Trainer
from robot_hand.utils.seed import set_seed

import wandb
import numpy as np

# Set up logging
logger = logging.getLogger(__name__)


def setup_logging() -> None:
    """Configure logging for the training script."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def create_mujoco_config(env_config: DictConfig) -> MujocoConfig:
    """Create MujocoConfig from Hydra configuration."""
    return MujocoConfig(
        model_path=env_config.mujoco.model_path,
        render=env_config.mujoco.render,
        timestep=env_config.mujoco.timestep,
        frame_skip=env_config.mujoco.frame_skip,
    )


def get_environment_dimensions(env: MujocoWrapper) -> Tuple[int, int]:
    """Extract observation and action dimensions from environment."""
    obs = env.reset()
    if isinstance(obs, dict):
        obs_dim = obs["qpos"].shape[0] + obs["qvel"].shape[0]
    else:
        obs_dim = obs.shape[0]
    action_dim = env.data.ctrl.shape[0]
    return obs_dim, action_dim


def setup_wandb(cfg: DictConfig) -> None:
    """Initialize Weights & Biases logging if configured."""
    # Currently commented out in original implementation
    # wandb_cfg = cfg.wandb.config
    # wandb.init(
    #     project=wandb_cfg.project,
    #     group=wandb_cfg.group,
    #     config=OmegaConf.to_container(cfg, resolve=True),
    # )
    pass


def create_checkpoint_directory() -> str:
    """Ensure logs directory exists and return checkpoint path."""
    logs_dir = "logs"
    os.makedirs(logs_dir, exist_ok=True)
    return os.path.join(logs_dir, "init_checkpoint.pt")


@hydra.main(version_base=None, config_path="../../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training loop."""
    setup_logging()
    
    logger.info("Starting training with configuration:")
    logger.info(cfg)

    # Set seed for reproducibility
    set_seed(cfg.seed)

    # Setup environment
    mujoco_config = create_mujoco_config(cfg.env)
    env = MujocoWrapper(mujoco_config)
    
    try:
        # Get environment dimensions and create model
        obs_dim, action_dim = get_environment_dimensions(env)
        logger.info(f"Observation dimension: {obs_dim}, Action dimension: {action_dim}")
        
        model = SimplePolicy(obs_dim, action_dim)

        # Setup experiment tracking
        setup_wandb(cfg)

        # Create trainer and run training
        trainer = Trainer(cfg, env, model)
        
        logger.info("Starting training...")
        trainer.train(num_episodes=cfg.training.get("num_episodes", 500))

        # Save checkpoint
        checkpoint_path = create_checkpoint_directory()
        trainer.save_checkpoint(path=checkpoint_path)
        logger.info(f"Checkpoint saved to: {checkpoint_path}")

    finally:
        # Ensure environment is always closed
        env.close()
        # wandb.finish()  # Uncomment when wandb is enabled


if __name__ == "__main__":
    main()
