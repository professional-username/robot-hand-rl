import os
from dataclasses import dataclass
import mujoco
from mujoco import MjModel, MjSim, MjViewer




@dataclass
class MujocoConfig:
    model_path: str
    render: bool = False
    timestep: float = 0.002
    frame_skip: int = 1




class MujocoWrapper:
    def __init__(self, cfg: MujocoConfig):
        # if mujoco is None:
        #     raise RuntimeError("mujoco python package not available. Install mujoco from PyPI or follow MuJoCo install docs.")

        if not os.path.exists(cfg.model_path):
            raise FileNotFoundError(f"MuJoCo model not found: {cfg.model_path}")

        self.model = MjModel.from_xml_path(cfg.model_path)
        self.sim = MjSim(self.model)
        self.viewer = None
        self.cfg = cfg


        if cfg.render:
            try:
                self.viewer = MjViewer(self.sim)
            except Exception:
                self.viewer = None


    def reset(self):
        self.sim.reset()
        return self._get_obs()


    def step(self, action):
        # action should be an array compatible with actuators
        for _ in range(self.cfg.frame_skip):
        self.sim.data.ctrl[:] = action
        self.sim.step()
        if self.viewer is not None:
        self.viewer.render()
        return self._get_obs()


    def _get_obs(self):
        # minimal observation
        return {
        "qpos": self.sim.data.qpos.copy(),
        "qvel": self.sim.data.qvel.copy(),
        }


    def close(self):
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
