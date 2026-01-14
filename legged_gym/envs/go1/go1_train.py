import torch
import numpy as np
from legged_gym.envs.base.legged_robot_torch import Legged_Robot_Torch
from motrixsim.render import Color
# GAIT_PHASES = {
#     # trot (diagonals together).
#     "trot": np.array([0, 0.5, 0.5, 0]),
#     # walk (staggered diagonals).
#     "walk": np.array([0, 0.5 * np.pi, np.pi, 1.5 * np.pi]),
#     # pace (same side legs together).
#     "pace": np.array([0, np.pi, 0, np.pi]),
#     # bound (front and back legs together).
#     "bound": np.array([0, 0, np.pi, np.pi]),
#     # pronk (all legs together).
#     "pronk": np.array([0, 0, 0, 0]),
# }


class Go1_train_env(Legged_Robot_Torch):
    def __init__(self, Cfg, headless):
        super().__init__(Cfg, headless)
        self.feet_site_init()
        self.feet_pos = torch.zeros(
            self.num_envs, len(self.config.asset.foot_site), 3, device=self.device, requires_grad=False
        )
        self.feet_phase = torch.zeros(
            self.num_envs, len(self.config.asset.foot_site), device=self.device, requires_grad=False
        )

    def feet_site_init(self):
        self.feet_site = []
        for j in self.config.asset.foot_site:
            for i in self.model.site_names:
                print(j)
                if j in i:
                    self.feet_site.append(self.model.get_site(i))
                    break
    # 

    def _sync_dof_data(self):
        # contact_datas = []
        # contact_data = self.model.get_sensor_value("fr1", self.datas)
        # contact_data = self.model.get_sensor_value("fr1", self.datas)
        # contact_data = self.model.get_sensor_value("fr1", self.datas)
        # contact_data = self.model.get_sensor_value("fr1", self.datas)
        # print(contact_data[0, 0])
        super()._sync_dof_data()
        if self.headless is False:
            num_contacts = int(self.contact_data[0, 0, 0])
            # print(num_contacts)
            contact_data = self.contact_data[:, 0, :].numpy()
            num_contacts = min(1, num_contacts)
            for i in range(num_contacts):
                if i > 1:
                    print(type(contact_data))
                    print(self.contact_data[:, 0, :])
                # Each contact has 12 values
                offset = 1 + i * 12

                # Extract force components (scalars, not vectors!)
                force_normal_mag = contact_data[0, offset + 0]  # Normal force magnitude
                force_tangent0_mag = contact_data[0, offset + 1]  # Tangent 0 force magnitude
                force_tangent1_mag = contact_data[0, offset + 2]  # Tangent 1 force magnitude

                # Extract contact position
                contact_pos = contact_data[0, offset + 3 : offset + 6]

                # Extract normal vector
                normal = contact_data[0, offset + 6 : offset + 9]

                # Extract first tangent vector
                tangent0 = contact_data[0, offset + 9 : offset + 12]

                # Compute second tangent vector: tangent1 = tangent0 × normal
                tangent1 = np.cross(tangent0, normal)

                # Scale force magnitudes for visualization
                force_scale = 0.01

                # Compute force vectors for visualization
                # Normal force vector (green arrow)
                normal_force_end = contact_pos + normal * force_normal_mag * force_scale

                # Tangent 0 force vector (red arrow)
                tangent0_force_end = contact_pos + tangent0 * force_tangent0_mag * force_scale

                # Tangent 1 force vector (blue arrow)
                tangent1_force_end = contact_pos + tangent1 * force_tangent1_mag * force_scale

                # Draw contact point (small white sphere)
                
                self._render.gizmos.draw_sphere(0.02, contact_pos, color=Color.rgb(1, 1, 1))

                # Draw normal force arrow (green - perpendicular to surface)
                self._render.gizmos.draw_arrow(contact_pos, normal_force_end, color=Color.rgb(0, 1, 0))

                # Draw tangent 0 force arrow (red - friction direction 0)
                self._render.gizmos.draw_arrow(contact_pos + normal * 0.01, tangent0_force_end, color=Color.rgb(1, 0, 0))

                # Draw tangent 1 force arrow (blue - friction direction 1)
                self._render.gizmos.draw_arrow(contact_pos + normal * 0.01, tangent1_force_end, color=Color.rgb(0, 0, 1))
        # print("#################")
        # print(contact_data)
        
        for i in range(len(self.config.asset.foot_site)):
            self.feet_pos[:, i] = torch.from_numpy(self.feet_site[i].get_pose(self.datas))[:, :3]
        # print(self.feet_pos[0, 0, 2])

    def post_physics_step(self):
        # print('##########')
        # print(self.pose[0])
        # print(self.pose[1])
        period = 0.6
        self.phase = (self.episode_length_buf * self.dt) % period / period
        self.feet_phase[:, 0] = self.phase
        self.feet_phase[:, 3] = self.phase

        self.feet_phase[:, 1] = (self.phase + 0.5) % 1
        self.feet_phase[:, 2] = (self.phase + 0.5) % 1
        super().post_physics_step()

    def compute_obs(self):
        # raise NotImplementedError("compute_obs() must be implemented for env")
        diff = self.dof_pos - self.default_angles
        # self.obs[:, :3] = self.linear_vel * self.config.normalization.obs_scales.lin_vel
        self.obs[:, :3] = self.gyro * self.config.normalization.obs_scales.ang_vel
        self.obs[:, 3:6] = self.gravity
        self.obs[:, 6:18] = diff * self.config.normalization.obs_scales.dof_pos
        self.obs[:, 18:30] = self.dof_vel * self.config.normalization.obs_scales.dof_vel
        self.obs[:, 30:42] = self.actions
        self.obs[:, 42:45] = self.commands * self.commands_scale
        self.obs[:, 45:49] = self.feet_phase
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
            self.privileged_obs_buf[:, 48:52] = self.feet_phase

    # def _reward_feet_air_time(self):
    #     # Reward long steps
    #     # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
    #     # contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
    #     contact_filt = torch.logical_or(self.contacts, self.last_contacts)
    #     self.last_contacts = self.contacts
    #     first_contact = (self.feet_air_time > 0.0) * contact_filt
    #     self.feet_air_time += self.dt
    #     rew_airTime = torch.sum(
    #         (self.feet_air_time - 0.25) * first_contact, dim=1
    #     )  # reward only on first contact with the ground
    #     rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1  # no reward for zero command
    #     self.feet_air_time *= ~contact_filt
    #     return rew_airTime
    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        # contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        contact = self.foot_force[:, :, 0] > 1.
        # print(contact)
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        # contact_filt = torch.logical_or(self.contacts, self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.25) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum(
            (self.feet_air_time - 0.25) * first_contact, dim=1
        )  # reward only on first contact with the ground
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1  # no reward for zero command
        self.feet_air_time *= ~contact_filt
        return rew_airTime

    # def _reward_contact(self):
    #     # res = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)
    #     contact = self.foot_force[:, :, 0] > 1.
    #     for i in range(len(self.feet_site)):
    #         is_contact = (self.feet_phase[:, i] < 0.6) | (torch.norm(self.commands[:, :2], dim=1) < 0.1)
    #         res += ~(self.contacts[:, i] ^ is_contact)
    #     # self.contacts
    #     return res
    def _reward_contact(self):
        contact = self.foot_force[:, :, 0] > 1.
        res = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device, requires_grad=False)
        for i in range(len(self.feet_site)):
            is_contact = (self.feet_phase[:, i] < 0.6) | (torch.norm(self.commands[:, :2], dim=1) < 0.1)
            res += ~(contact[:, i] ^ is_contact)
        return res

    def _reward_swing_feet_z(self):
        contact = self.foot_force[:, :, 0] > 1.
        pos_error = torch.square((self.feet_pos[:, :, 2] - 0.08)) * ~contact
        # print (torch.sum(pos_error, dim=1))
        return torch.sum(pos_error, dim=1)
