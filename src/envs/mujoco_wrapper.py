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

        return self._get_obs(), self._get_reward(), False, False, {}

    def _get_obs(self):
        # Use sensor data if available, otherwise fallback to qpos/qvel
        if self.model.nsensor > 0:
            return self.data.sensordata.copy()
        return {"qpos": self.data.qpos.copy(), "qvel": self.data.qvel.copy()}

    def _get_reward(self):
        # Check if the required bodies exist
        try:
            palm_pos = self.data.body("left_palm").xpos
            # Try to get cube position, but it might not exist
            cube_pos = self.data.body("cube").xpos
            
            distance = np.linalg.norm(palm_pos - cube_pos)
            
            # Simple dense reward: negative distance
            reward = -distance
            
            # Bonus for lifting (if cube is > 5cm off the table)
            if cube_pos[2] > 0.05:
                reward += 1.0
                
            return reward
        except KeyError:
            # Return a default reward if bodies don't exist
            # For testing, we can use a simple reward based on palm position
            # Let's use distance from origin
            palm_pos = self.data.body("left_palm").xpos
            return -np.linalg.norm(palm_pos)
        except:
            # Fallback
            return 0.0

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
