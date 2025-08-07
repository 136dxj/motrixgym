from motrixsim import SceneData, SceneModel, load_model
import numpy as np
from motrixsim.render import RenderApp
from legged_gym.envs.base.legged_robot_torch import Legged_Robot_Torch
from legged_gym.addr import LEGGED_GYM_ENVS_DIR
import torch


class Go1_torch_env(Legged_Robot_Torch):
    def __init__(self, Cfg):
        super().__init__(Cfg)
        self.commands_scale = torch.tensor(
            (
                [
                    self.config.normalization.obs_scales.lin_vel,
                    self.config.normalization.obs_scales.lin_vel,
                    self.config.normalization.obs_scales.ang_vel,
                ]
            ),
            dtype=torch.float32,
        )
        self.model.options.timestep = self.config.sim.dt
        self.ground = self.model.get_geom_index(self.config.asset.ground)  #########
        self.termination_contact = []
        self.cquerys = []
        for i in range(self.config.env.num_envs):
            self.cquerys.append(self.model.get_contact_query(self.datas[i]))
        for name in self.config.asset.terminate_after_contacts_on:
            self.termination_contact.append(self.model.get_geom_index(name))

    def check_termination(self):
        """Check if environments need to be reset"""
        for i in range(self.config.env.num_envs):
            self.reset_buf[i] = any(self.cquerys[i].is_colliding([[self.termination_contact[0], self.ground]]))
        self.time_out_buf = self.episode_length_buf >= self.max_episode_length

        self.reset_buf = self.time_out_buf | self.reset_buf

    def reset_ids(self, env_ids):
        super().reset_ids(env_ids)
        for i in env_ids:
            self.cquerys[i] = self.model.get_contact_query(self.datas[i])

    def compute_obs(self):
        diff = self.dof_pos - self.default_angles
        self.obs[:, :3] = self.gravity
        self.obs[:, 3:6] = self.commands * self.commands_scale
        self.obs[:, 6:18] = (
            diff[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]] * self.config.normalization.obs_scales.dof_pos
        )
        self.obs[:, 18:30] = (
            self.dof_vel[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]] * self.config.normalization.obs_scales.dof_vel
        )
        self.obs[:, 30:42] = self.actions[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]
