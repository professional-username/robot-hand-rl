import os
import logging
import hydra
from omegaconf import OmegaConf

from envs.mujoco_wrapper import MujocoWrapper, MujocoConfig
from models.policy import SimplePolicy
from trainers.trainer import Trainer
from utils.seed import set_seed

import wandb

# Set up logging
logger = logging.getLogger(__name__)


def setup_logging():
    """Configure logging for the training script."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def create_mujoco_config(env_config):
    """Create MujocoConfig from Hydra configuration."""
    # Handle path issues due to Hydra changing working directory
    model_path = env_config.mujoco.model_path
    # Get the original working directory to find the model file
    original_cwd = hydra.utils.get_original_cwd()
    # Construct the absolute path
    absolute_model_path = os.path.join(original_cwd, model_path)

    return MujocoConfig(
        model_path=absolute_model_path,
        render=env_config.mujoco.render,
        timestep=env_config.mujoco.timestep,
        frame_skip=env_config.mujoco.frame_skip,
    )


def get_environment_dimensions(env):
    """Extract observation and action dimensions from environment."""
    obs = env.reset()
    if isinstance(obs, dict):
        obs_dim = obs["qpos"].shape[0] + obs["qvel"].shape[0]
    else:
        obs_dim = obs.shape[0]
    action_dim = env.data.ctrl.shape[0]
    return obs_dim, action_dim


def setup_wandb(cfg):
    """Initialize Weights & Biases logging if configured."""
    wandb_cfg = cfg.wandb.config
    wandb.init(
        project=wandb_cfg.project,
        entity=wandb_cfg.entity,
        group=wandb_cfg.group,
        tags=wandb_cfg.tags,
        config=OmegaConf.to_container(cfg, resolve=True),
    )


def create_checkpoint_directory():
    """Ensure logs directory exists and return checkpoint path."""
    # Use the original working directory to save checkpoints
    original_cwd = hydra.utils.get_original_cwd()
    logs_dir = os.path.join(original_cwd, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    return os.path.join(logs_dir, "init_checkpoint.pt")


def run_training(cfg, env):
    """Run the main training process."""
    # Get environment dimensions and create model
    obs_dim, action_dim = get_environment_dimensions(env)
    logger.info(f"Observation dimension: {obs_dim}, Action dimension: {action_dim}")

    model = SimplePolicy(obs_dim, action_dim)

    # Setup experiment tracking
    setup_wandb(cfg)

    # Import and setup reward function
    from envs.reward_functions import distance_reward
    
    # Create trainer with reward function
    trainer = Trainer(cfg, env, model, reward_fn=distance_reward)

    logger.info("Starting training...")
    trainer.train(num_episodes=cfg.training.get("num_episodes", 500))

    # Save checkpoint
    checkpoint_path = create_checkpoint_directory()
    trainer.save_checkpoint(path=checkpoint_path)
    logger.info(f"Checkpoint saved to: {checkpoint_path}")
    
    # Log the checkpoint to wandb
    wandb.save(checkpoint_path)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg):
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
        run_training(cfg, env)
    finally:
        # Ensure environment is always closed
        env.close()
        wandb.finish()


if __name__ == "__main__":
    main()
