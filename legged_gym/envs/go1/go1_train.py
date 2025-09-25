import torch

from legged_gym.envs.base.legged_robot_torch import Legged_Robot_Torch


class Go1_train_env(Legged_Robot_Torch):
    # def __init__(self, Cfg):
    #     super().__init__(Cfg)
    def compute_obs(self):
        # raise NotImplementedError("compute_obs() must be implemented for env")
        diff = self.dof_pos - self.default_angles
        self.obs[:, :3] = self.linear_vel * self.config.normalization.obs_scales.lin_vel
        self.obs[:, :3] = self.gyro * self.config.normalization.obs_scales.ang_vel
        self.obs[:, 3:6] = self.gravity
        self.obs[:, 6:18] = diff * self.config.normalization.obs_scales.dof_pos
        self.obs[:, 18:30] = self.dof_vel * self.config.normalization.obs_scales.dof_vel
        self.obs[:, 30:42] = self.actions
        self.obs[:, 42:45] = self.commands * self.commands_scale
        # self.obs[:, :3] = self.linear_vel * self.config.normalization.obs_scales.lin_vel
        # self.obs[:, 3:6] = self.gyro * self.config.normalization.obs_scales.ang_vel
        # self.obs[:, 6:9] = self.gravity
        # self.obs[:, 9:21] = diff * self.config.normalization.obs_scales.dof_pos
        # self.obs[:, 21:33] = self.dof_vel * self.config.normalization.obs_scales.dof_vel
        # self.obs[:, 33:45] = self.actions
        # self.obs[:, 45:48] = self.commands * self.commands_scale
        if self.config.env.num_privileged_obs is not None:
            self.privileged_obs_buf[:, :3] = self.linear_vel * self.config.normalization.obs_scales.lin_vel
            self.privileged_obs_buf[:, 3:6] = self.gyro * self.config.normalization.obs_scales.ang_vel
            self.privileged_obs_buf[:, 6:9] = self.gravity
            self.privileged_obs_buf[:, 9:21] = diff * self.config.normalization.obs_scales.dof_pos
            self.privileged_obs_buf[:, 21:33] = self.dof_vel * self.config.normalization.obs_scales.dof_vel
            self.privileged_obs_buf[:, 33:45] = self.actions
            self.privileged_obs_buf[:, 45:48] = self.commands * self.commands_scale

    #     self.commands_scale = torch.tensor(
    #         (
    #             [
    #                 self.config.normalization.obs_scales.lin_vel,
    #                 self.config.normalization.obs_scales.lin_vel,
    #                 self.config.normalization.obs_scales.ang_vel,
    #             ]
    #         ),
    #         dtype=torch.float32,
    #     )
    #     self.model.options.timestep = self.config.sim.dt
    #     self.ground = self.model.get_geom_index(self.config.asset.ground)  #########
    #     self.termination_contact = []
    #     self.cquerys = []
    #     for i in range(self.config.env.num_envs):
    #         self.cquerys.append(self.model.get_contact_query(self.datas[i]))
    #     for name in self.config.asset.terminate_after_contacts_on:
    #         self.termination_contact.append(self.model.get_geom_index(name))

    # def check_termination(self):
    #     """Check if environments need to be reset"""
    #     for i in range(self.config.env.num_envs):
    #         self.reset_buf[i] = any(self.cquerys[i].is_colliding([[self.termination_contact[0], self.ground]]))
    #     self.time_out_buf = self.episode_length_buf >= self.max_episode_length

    #     self.reset_buf = self.time_out_buf | self.reset_buf

    # def reset_ids(self, env_ids):
    #     super().reset_ids(env_ids)
    #     for i in env_ids:
    #         self.cquerys[i] = self.model.get_contact_query(self.datas[i])
    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        # contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        contact_filt = torch.logical_or(self.contacts, self.last_contacts)
        self.last_contacts = self.contacts
        first_contact = (self.feet_air_time > 0.0) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum(
            (self.feet_air_time - 0.3) * first_contact, dim=1
        )  # reward only on first contact with the ground
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1  # no reward for zero command
        self.feet_air_time *= ~contact_filt
        return rew_airTime
