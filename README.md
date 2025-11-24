# Robot Hand

A reinforcement learning project for training policies to control a robot hand in MuJoCo.

## Setup

This project uses `devenv` for development environment management.

First, enter the development environment:
```bash
devenv shell
```

Then install Python dependencies:
```bash
uv sync
```

## Training

Run the training script:
```bash
python src/scripts/run_train.py
```

## Project Structure

- `src/`: Source code
- `configs/`: Configuration files
- `mujoco/`: MuJoCo model files
- `tests/`: Test files
- `devenv.nix`, `devenv.yaml`: Development environment configuration
