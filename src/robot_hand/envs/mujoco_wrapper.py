import os
from dataclasses import dataclass
import mujoco
import mujoco.viewer


@dataclass
class MujocoConfig:
    model_path: str
    render: bool = False
    timestep: float = 0.002
    frame_skip: int = 1


class MujocoWrapper:
    def __init__(self, cfg: MujocoConfig):
        if not os.path.exists(cfg.model_path):
            raise FileNotFoundError(f"MuJoCo model not found: {cfg.model_path}")
        self.cfg = cfg
        self.model = mujoco.MjModel.from_xml_path(cfg.model_path)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = cfg.timestep
        self.viewer = None

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        return self._get_obs()

    def step(self, action):
        self.data.ctrl[:] = action
        for _ in range(self.cfg.frame_skip):
            mujoco.mj_step(self.model, self.data)
        if self.cfg.render:
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch(self.model, self.data)
        return self._get_obs()

    def _get_obs(self):
        return {"qpos": self.data.qpos.copy(), "qvel": self.data.qvel.copy()}
