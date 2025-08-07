from motrixsim import SceneData, SceneModel, load_model
import numpy as np
from motrixsim.render import RenderApp
from legged_gym.envs.base.legged_robot_torch import Legged_Robot_Torch
from legged_gym.addr import LEGGED_GYM_ENVS_DIR
import torch

# Foot order:"FR", "FL", "RR", "RL".
GAIT_PHASES = {
    # trot (diagonals together).
    0: np.array([0, np.pi, np.pi, 0]),
    # walk (staggered diagonals).
    1: np.array([0, 0.5 * np.pi, np.pi, 1.5 * np.pi]),
    # pace (same side legs together).
    2: np.array([0, np.pi, 0, np.pi]),
    # bound (front and back legs together).
    3: np.array([0, 0, np.pi, np.pi]),
    # pronk (all legs together).
    4: np.array([0, 0, 0, 0]),
}


def quat_rotate_inverse(q, v):
    shape = q.shape
    q_w = q[:, -1]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w**2 - 1.0).unsqueeze(-1)
    b = torch.cross(q_vec, v, dim=-1) * q_w.unsqueeze(-1) * 2.0
    c = (
        q_vec
        * torch.bmm(q_vec.view(shape[0], 1, 3), v.view(shape[0], 3, 1)).squeeze(-1)
        * 2.0
    )
    return a - b + c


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
        # print(self.model.sites)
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
        self.phase = torch.zeros(
            self.num_envs,
            len(self.config.asset.foot_name),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.foot_pos = torch.zeros(
            self.num_envs,
            len(self.config.asset.foot_name),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.foot_tar = torch.zeros(
            self.num_envs,
            len(self.config.asset.foot_name),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.foot_site = []

        self.phase[:] = torch.from_numpy(GAIT_PHASES[self.gait]).to(self.device)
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
            self.foot_site.append(self.model.get_site(name))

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

    def get_rz(self, swing_height=0.14):
        def cubic_bezier_interpolation(y_start, y_end, x):
            y_diff = y_end - y_start
            bezier = x**3 + 3 * (x**2 * (1 - x))
            return y_start + y_diff * bezier

        # self.reset_buf.nonzero(as_tuple=False).flatten()
        x = (self.phase + torch.pi) / (2 * torch.pi)
        # print(x)
        for i in range(len(self.config.asset.foot_name)):
            env_ids = (x[:, i] > 0.5).nonzero(as_tuple=False).flatten()
            env_ids1 = (x[:, i] <= 0.5).nonzero(as_tuple=False).flatten()
            self.foot_tar[env_ids, i] = cubic_bezier_interpolation(
                swing_height, 0, 2 * x[env_ids, i] - 1
            )
            self.foot_tar[env_ids1, i] = cubic_bezier_interpolation(
                0, swing_height, 2 * x[env_ids1, i]
            )

        # print("##########")
        # print(env_ids)
        # print(env_ids1)

        self.foot_tar += 0.022
        # stance = cubic_bezier_interpolation(0, swing_height, 2 * x)
        # swing = cubic_bezier_interpolation(swing_height, 0, 2 * x - 1)

    def reset_ids(self, env_ids):
        super().reset_ids(env_ids)
        for i in env_ids:
            self.cquerys[i] = self.model.get_contact_query(self.datas[i])
        self.feet_air_time[env_ids, :] = 0

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        self.phase += self.dt
        self.phase = torch.fmod(self.phase + torch.pi, 2 * torch.pi) - torch.pi

    # def compute_obs(self):
    #     diff = self.dof_pos - self.default_angles
    #     self.obs[:, :3] = self.gyro * self.config.normalization.obs_scales.ang_vel
    #     self.obs[:, 3:6] = self.gravity
    #     self.obs[:, 6:9] = self.commands * self.commands_scale
    #     self.obs[:, 9:21] = diff * self.config.normalization.obs_scales.dof_pos
    #     self.obs[:, 21:33] = self.dof_vel * self.config.normalization.obs_scales.dof_vel
    #     self.obs[:, 33:45] = self.actions
    #     if self.config.noise.add_noise:
    #         self.obs += (2 * torch.rand_like(self.obs) - 1) * self.noise_scale_vec

    # def get_data(self):
    #     for i in range(self.config.env.num_envs):
    #         self.linear_vel[i] = torch.from_numpy(
    #             self.model.get_sensor_value(
    #                 self.config.sensor.local_linvel, self.datas[i]
    #             )
    #         )  # .to(self.device)
    #         self.gyro[i] = torch.from_numpy(
    #             self.model.get_sensor_value(self.config.sensor.gyro, self.datas[i])
    #         )  # .to(
    #         #     self.device
    #         # )
    #         for j in range(len(self.config.asset.foot_name)):
    #             self.foot_pos[i, j] = torch.from_numpy(
    #                 self.foot_site[j].get_pose(self.datas[i])[2:3]
    #             )
    #         self.pose[i] = torch.from_numpy(
    #             self.bodys[i].get_pose(self.datas[i])
    #         )  # .to(self.device)
    #     self.gravity = quat_rotate_inverse(self.pose[:, 3:7], self.g)

    # def compute_obs(self):
    #     diff = self.dof_pos - self.default_angles
    #     # self.obs[:, :3] = self.gyro * self.config.normalization.obs_scales.ang_vel
    #     self.obs[:, :3] = self.gravity
    #     self.obs[:, 3:6] = self.commands * self.commands_scale
    #     self.obs[:, 6:18] = (
    #         diff[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]
    #         * self.config.normalization.obs_scales.dof_pos
    #     )
    #     self.obs[:, 18:30] = (
    #         self.dof_vel[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]
    #         * self.config.normalization.obs_scales.dof_vel
    #     )
    #     self.obs[:, 30:42] = self.actions[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]

    # def compute_obs(self):
    #     diff = self.dof_pos - self.default_angles
    #     self.obs = torch.cat(
    #         (
    #             self.gyro * self.config.normalization.obs_scales.ang_vel,
    #             self.gravity,
    #             diff * self.config.normalization.obs_scales.dof_pos,
    #             self.dof_vel * self.config.normalization.obs_scales.dof_vel,
    #             self.actions,
    #             self.commands * self.commands_scale,
    #         ),
    #         dim=-1,
    #     )
    #     self.last_actions = self.actions
    #     if self.config.noise.add_noise:
    #         self.obs += (2 * torch.rand_like(self.obs) - 1) * self.noise_scale_vec

    # def _get_noise_scale_vec(self):
    #     noise_vec = torch.zeros_like(self.obs[0])
    #     self.add_noise = self.config.noise.add_noise
    #     noise_scales = self.config.noise.noise_scales
    #     noise_level = self.config.noise.noise_level
    #     noise_vec[:3] = (
    #         noise_scales.ang_vel
    #         * noise_level
    #         * self.config.normalization.obs_scales.ang_vel
    #     )
    #     noise_vec[3:6] = noise_scales.gravity * noise_level
    #     noise_vec[6:9] = 0.0
    #     noise_vec[9:21] = (
    #         noise_scales.dof_pos
    #         * noise_level
    #         * self.config.normalization.obs_scales.dof_pos
    #     )
    #     noise_vec[21:33] = (
    #         noise_scales.dof_vel
    #         * noise_level
    #         * self.config.normalization.obs_scales.dof_vel
    #     )
    #     noise_vec[33:45] = 0.0
    #     return noise_vec

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        # contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        contact_filt = torch.logical_or(self.contact, self.last_contact)
        self.last_contact = self.contact
        first_contact = (self.feet_air_time > 0.0) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum(
            (self.feet_air_time - 0.3) * first_contact, dim=1
        )  # reward only on first contact with the ground
        rew_airTime *= (
            torch.norm(self.commands[:, :2], dim=1) > 0.1
        )  # no reward for zero command
        self.feet_air_time *= ~contact_filt
        # print(self.feet_air_time)
        return rew_airTime

    def _reward_feet_phase(self):
        self.get_rz()
        # print(self.foot_tar)
        error = torch.sum(torch.square(self.foot_tar - self.foot_pos), dim=1)
        # print(torch.exp(-error / 0.01))
        return torch.exp(-error / 0.01)
