from motrixsim import SceneData, SceneModel, load_model
import numpy as np
from motrixsim.render import RenderApp
from legged_gym.envs.base.legged_robot_torch import Legged_Robot_Torch
from legged_gym.addr import LEGGED_GYM_ENVS_DIR
import torch


class Go1_train_env(Legged_Robot_Torch):
    def __init__(self, Cfg):
        super().__init__(Cfg)
        self.gait = 0
        self.commands_scale = torch.tensor(
            (
                [
                    self.config.normalization.obs_scales.lin_vel,
                    self.config.normalization.obs_scales.lin_vel,
                    self.config.normalization.obs_scales.ang_vel,
                ]
            ),
            dtype=torch.float32,
            device=self.device,
        )
        self.model.options.timestep = self.config.sim.dt
        self.ground = self.model.get_geom_index(self.config.asset.ground)  #########
        self.contact = torch.zeros(
            (self.num_envs, len(self.config.asset.foot_name)),
            dtype=torch.bool,
            device=self.device,
        )
        self.last_contact = torch.zeros(
            (self.num_envs, len(self.config.asset.foot_name)),
            dtype=torch.bool,
            device=self.device,
        )
        self.feet_air_time = torch.zeros(
            self.num_envs,
            len(self.config.asset.foot_name),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )

        self.termination_contact = []
        self.foot = []
        self.cquerys = []
        for i in range(self.config.env.num_envs):
            self.cquerys.append(self.model.get_contact_query(self.datas[i]))
        for name in self.config.asset.terminate_after_contacts_on:
            self.termination_contact.append(
                [self.model.get_geom_index(name), self.ground]
            )
        for name in self.config.asset.foot_name:
            self.foot.append([self.model.get_geom_index(name), self.ground])
        # foot_connect = []
        # for i in len(self.foot):
        #     foot_connect.append([self.ground, self.foot[i]])

    def check_termination(self):
        """Check if environments need to be reset"""
        for i in range(self.config.env.num_envs):
            self.reset_buf[i] = any(
                self.cquerys[i].is_colliding(self.termination_contact)
            )
            self.contact[i, :] = torch.tensor(self.cquerys[i].is_colliding(self.foot))
        # print(self.contact[0])
        self.time_out_buf = self.episode_length_buf >= self.max_episode_length

        self.reset_buf = self.time_out_buf | self.reset_buf

    def reset_ids(self, env_ids):
        super().reset_ids(env_ids)
        for i in env_ids:
            self.cquerys[i] = self.model.get_contact_query(self.datas[i])
        self.feet_air_time[env_ids, :] = 0

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()

    def compute_obs(self):
        diff = self.dof_pos - self.default_angles
        # self.obs[:, :3] = self.gyro * self.config.normalization.obs_scales.ang_vel
        self.obs[:, :3] = self.gravity
        self.obs[:, 3:6] = self.commands * self.commands_scale
        self.obs[:, 6:18] = diff * self.config.normalization.obs_scales.dof_pos
        self.obs[:, 18:30] = self.dof_vel * self.config.normalization.obs_scales.dof_vel
        self.obs[:, 30:42] = self.actions

    def _get_noise_scale_vec(self):
        noise_vec = torch.zeros_like(self.obs[0])
        self.add_noise = self.config.noise.add_noise
        noise_scales = self.config.noise.noise_scales
        noise_level = self.config.noise.noise_level
        noise_vec[:3] = (
            noise_scales.ang_vel
            * noise_level
            * self.config.normalization.obs_scales.ang_vel
        )
        noise_vec[3:6] = noise_scales.gravity * noise_level
        noise_vec[6:18] = 0.0
        noise_vec[18:30] = (
            noise_scales.dof_pos
            * noise_level
            * self.config.normalization.obs_scales.dof_pos
        )
        noise_vec[30:42] = (
            noise_scales.dof_vel
            * noise_level
            * self.config.normalization.obs_scales.dof_vel
        )
        noise_vec[42:45] = 0.0
        return noise_vec

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        # contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        contact_filt = torch.logical_or(self.contact, self.last_contact)
        self.last_contact = self.contact
        first_contact = (self.feet_air_time > 0.0) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum(
            (self.feet_air_time - 0.5) * first_contact, dim=1
        )  # reward only on first contact with the ground
        rew_airTime *= (
            torch.norm(self.commands[:, :2], dim=1) > 0.1
        )  # no reward for zero command
        self.feet_air_time *= ~contact_filt
        # print(self.feet_air_time)
        return rew_airTime

    # def _reward_feet_phase(self):
