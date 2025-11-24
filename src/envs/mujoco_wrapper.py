import os
from dataclasses import dataclass
import mujoco
import mujoco.viewer
import numpy as np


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
        # ensure viewer exists
        if self.cfg.render and self.viewer is None:
            # hide large UI panels by default
            self.viewer = mujoco.viewer.launch_passive(
                self.model, self.data, show_left_ui=False, show_right_ui=False
            )

        # update controls + step while holding viewer lock (viewer runs its own thread)
        if self.viewer is not None:
            with self.viewer.lock():
                self.data.ctrl[:] = action
                for _ in range(self.cfg.frame_skip):
                    mujoco.mj_step(self.model, self.data)
            # copy state into the viewer and present one frame
            self.viewer.sync()
        else:
            # no viewer mode
            self.data.ctrl[:] = action
            for _ in range(self.cfg.frame_skip):
                mujoco.mj_step(self.model, self.data)

        # Always return terminated=False, truncated=False for now
        # Info can contain useful data for reward functions
        info = {
            'data': self.data,
            'model': self.model
        }
        return self._get_obs(), False, False, info

    def _get_obs(self):
        # Use sensor data if available, otherwise fallback to qpos/qvel
        if self.model.nsensor > 0:
            return self.data.sensordata.copy()
        return {"qpos": self.data.qpos.copy(), "qvel": self.data.qvel.copy()}


    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
