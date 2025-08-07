# Copyright (C) 2020-2025 Motphys Technology Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================


import numpy as np
from scipy.spatial.transform import Rotation

from legged_gym.envs.base.legged_robot_config_torch import LeggedRobotTorchCfg
from motrixsim import SceneData, load_model, step
from motrixsim.render import RenderApp
import torch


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


def torch_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(shape, device=device) + lower


def class_to_dict(obj) -> dict:
    if not hasattr(obj, "__dict__"):
        return obj
    result = {}
    for key in dir(obj):
        if key.startswith("_"):
            continue
        element = []
        val = getattr(obj, key)
        if isinstance(val, list):
            for item in val:
                element.append(class_to_dict(item))
        else:
            element = class_to_dict(val)
        result[key] = element
    return result


class Legged_Robot_Torch:
    def __init__(self, Cfg: LeggedRobotTorchCfg):
        self.config = Cfg
        self.env_init()
        self.render_init()
        self.buffer_init()
        self.device = self.config.sim.device
        self.dt = self.config.control.decimation * self.config.sim.dt
        self.reward_scales = class_to_dict(self.config.rewards.scales)
        self.max_episode_length_s = self.max_episode_length * self.dt
        self.config.domain_rand.push_interval = np.ceil(
            self.config.domain_rand.push_interval_s / self.dt
        )
        # self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)

        # self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)
        self._prepare_reward_function()

    def buffer_init(self):
        # init buffers
        k = False
        self.extras = {}
        self.device = self.config.sim.device
        unified_stiffness = False
        unified_damping = False
        self.dof_pos = torch.zeros(
            (self.config.env.num_envs, self.config.env.num_actions),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.dof_vel = torch.zeros(
            (self.config.env.num_envs, self.config.env.num_actions),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.commands = torch.zeros(
            (self.config.env.num_envs, 3),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.obs = torch.zeros(
            (self.config.env.num_envs, self.config.env.num_observations),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.kps = torch.ones(
            self.config.env.num_actions,
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.kds = torch.ones(
            self.config.env.num_actions,
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.episode_length_buf = torch.zeros(
            self.config.env.num_envs,
            dtype=torch.int32,
            device=self.device,
            requires_grad=False,
        )
        self.linear_vel = torch.zeros(
            (self.config.env.num_envs, 3),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.gyro = torch.zeros(
            (self.config.env.num_envs, 3),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.pose = torch.zeros(
            (self.config.env.num_envs, 7),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.actions = torch.zeros(
            (self.config.env.num_envs, self.config.env.num_actions),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.gravity = torch.zeros(
            (self.config.env.num_envs, 3),
            dtype=torch.float32,
            device=self.device,
            requires_grad=False,
        )
        self.push_robot_vel = np.zeros((self.config.env.num_envs, 3), dtype=np.float32)
        self.rew_buf = torch.zeros(
            self.config.env.num_envs,
            device=self.device,
            dtype=torch.float32,
            requires_grad=False,
        )
        self.last_dof_vel = torch.zeros_like(
            self.dof_vel,
            device=self.device,
            requires_grad=False,
        )
        self.noise_scale_vec = self._get_noise_scale_vec()
        self.g = torch.tensor(
            [0, 0, -1], dtype=torch.float32, device=self.device
        ).repeat((self.config.env.num_envs, 1))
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
        if self.config.env.num_privileged_obs is not None:
            self.privileged_obs_buf = torch.zeros(
                self.config.env.num_envs,
                self.num_privileged_obs,
                device=self.device,
                dtype=torch.float,
            )
        else:
            self.privileged_obs_buf = None
        self.joints = []
        names = self.model.joint_names
        for i in range(len(names)):
            self.joints.append(self.model.get_joint(names[i]))
        if type(self.config.control.stiffness) is int:
            self.kps = self.kps * self.config.control.stiffness
            self.kds = self.kds * self.config.control.damping
            k = True
        self.max_episode_length = self.config.sim.max_episode_length
        self.reset_buf = torch.zeros(
            self.config.env.num_envs, dtype=torch.bool, device=self.device
        )
        self.default_angles = torch.zeros(
            self.config.env.num_actions, dtype=torch.float32, device=self.device
        )
        found = False
        for i in range(self.model.num_actuators):
            for name in self.config.init_state.default_joint_angles.keys():
                # print(self.model.actuator_names[i])
                if name in self.model.actuator_names[i]:
                    self.default_angles[i] = (
                        self.config.init_state.default_joint_angles[name]
                    )
                    found = True
            if not found:
                self.default_angles[i] = self.config.init_state.default_joint_angles[
                    "default"
                ]
            # found = False
            # for name in self.config.limits.vel_limits.keys():
            #     if name in self.model.actuator_names[i]:
            #         self.dof_vel_limits[i] = self.config.limits.vel_limits[name]
            #         found = True
            # if not found:
            #     self.dof_vel_limits[i] = self.config.limits.vel_limits["default"]
            if not k:
                found = False
                for name in self.config.control.stiffness.keys():
                    if name in self.model.actuator_names[i]:
                        self.kps[i] = self.config.control.stiffness[name]
                        self.kds[i] = self.config.control.damping[name]
                        found = True
                    if found:
                        break
                if not found:
                    print("no found")
                    raise ValueError(f"PD gain of joint  were not defined")

        self.common_step_counter = 0
        self.last_actions = torch.zeros(
            self.config.env.num_actions, dtype=torch.float32, device=self.device
        )
        self.torque_limits = self.config.control.torque_limits
        self.num_privileged_obs = self.config.env.num_privileged_obs
        self.num_obs = self.config.env.num_observations
        self.num_actions = self.config.env.num_actions
        self.num_envs = self.config.env.num_envs
        if self.config.domain_rand.randomize_gains:
            self.kps, self.kds = self.compute_randomized_gains(self.num_envs)

    def compute_randomized_gains(self, num_envs):
        p_mult = (
            (
                self.config.domain_rand.stiffness_multiplier_range[0]
                - self.config.domain_rand.stiffness_multiplier_range[1]
            )
            * torch.rand(num_envs, self.num_actions, device=self.device)
            + self.config.domain_rand.stiffness_multiplier_range[1]
        ).float()
        d_mult = (
            (
                self.config.domain_rand.damping_multiplier_range[0]
                - self.config.domain_rand.damping_multiplier_range[1]
            )
            * torch.rand(num_envs, self.num_actions, device=self.device)
            + self.config.domain_rand.damping_multiplier_range[1]
        ).float()

        return p_mult * self.kps, d_mult * self.kds

    def get_observations(self):
        return self.obs

    def get_privileged_observations(self):
        return self.privileged_obs_buf

    def buffer_reset(self):
        pass

    def render_init(self):
        # Create render window for visualization
        self._render = RenderApp()
        # Launch the render with the model
        self._render.launch(self.model, self.config.env.num_envs, self.spaces)

    def env_init(self):
        # The scene description file
        path = self.config.asset.file
        # Load the scene model
        self.model = load_model(path)
        self.model.options.timestep = self.config.sim.dt
        # Create the physics data of the model
        self.datas = []
        self.bodys = []
        self.spaces = []
        row = int(np.sqrt(self.config.env.num_envs))
        l = self.config.env.space
        for i in range(self.config.env.num_envs):
            data = SceneData(self.model)
            self.model.forward_kinematic(data)
            body = self.model.get_body(self.config.asset.body_name)
            self.datas.append(data)
            self.bodys.append(body)
            self.spaces.append([int(i / row) * l, (i % row) * l, 0])

    def step(self, actions):
        # Apply actuations, simulate, call self.post_physics_step()

        self.actions = actions.to(self.device)
        for _ in range(self.config.control.decimation):
            self.torques = self._compute_torques(self.actions)
            # self.torques_numpy = self.torques.to(self.config.sim.sim_device).detach().numpy()
            self.torques_numpy = self.torques.detach().numpy()
            for i in range(self.config.env.num_envs):
                self.datas[i].actuator_ctrls = self.torques_numpy[i]
                step(self.model, self.datas[i])
        self.post_physics_step()
        self.compute_obs()
        return (
            self.obs,
            self.privileged_obs_buf,
            self.rew_buf,
            self.reset_buf,
            self.extras,
        )

    def render(self):
        """Render the scene"""
        self._render.sync(self.datas)

    def post_physics_step(self):  #################
        """check terminations, compute observations and rewards
        calls self._post_physics_step_callback() for common computations
        calls self._draw_heightmap_vis() if needed
        """
        self.episode_length_buf[:] += 1
        self.common_step_counter += 1

        # prepare quantities
        self.get_data()
        self._sync_dof_data()
        self._post_physics_step_callback()
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_ids(env_ids)

    def get_data(self):
        for i in range(self.config.env.num_envs):
            self.linear_vel[i] = torch.from_numpy(
                self.model.get_sensor_value(
                    self.config.sensor.local_linvel, self.datas[i]
                )
            )  # .to(self.device)
            self.gyro[i] = torch.from_numpy(
                self.model.get_sensor_value(self.config.sensor.gyro, self.datas[i])
            )  # .to(
            #     self.device
            # )
            self.pose[i] = torch.from_numpy(
                self.bodys[i].get_pose(self.datas[i])
            )  # .to(self.device)
            # inv_rotation = Rotation.from_quat(self.pose[i, 3:7].detach().numpy()).inv()
            # self.gravity[i] = torch.from_numpy(inv_rotation.apply(np.array([0.0, 0.0, -1.0]))).to(self.device)
        self.gravity = quat_rotate_inverse(self.pose[:, 3:7], self.g)

    def _post_physics_step_callback(self):
        """Callback called before computing terminations, rewards, and observations
        Default behaviour: Compute ang vel command based on target and heading,
        compute measured terrain heights and randomly push robots
        """

        env_ids = (self.episode_length_buf % 100 == 0).nonzero(as_tuple=False).flatten()
        self.resample_commands(env_ids)
        if self.config.domain_rand.push_robots and (
            self.common_step_counter % self.config.domain_rand.push_interval == 0
        ):
            self._push_robots()

    def _push_robots(self):
        """Random pushes the robots. Emulates an impulse by setting a randomized base velocity."""
        max_vel = self.config.domain_rand.max_push_vel_xy
        self.push_robot_vel[:, :2] = (
            2 * max_vel * np.random.random((self.num_envs, 2)) - max_vel
        )
        # torch_rand_float(
        # -max_vel, max_vel, (self.num_envs, 2), device=self.device
        # )  # lin vel x/y
        for i in range(self.num_envs):
            self.bodys[i].floatingbase.set_global_linear_velocity(
                self.datas[i], self.push_robot_vel[i]
            )
        # self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))

    def check_termination(self):
        """Check if environments need to be reset"""
        self.time_out_buf = self.episode_length_buf >= self.max_episode_length
        self.reset_buf = self.time_out_buf

    def reset_dofs(self, env_ids):
        for j in env_ids:
            for i in range(self.config.env.num_actions):
                self.joints[i].set_dof_pos(self.datas[j], [self.default_angles[i]])

    def reset_states(self, env_ids):
        pass

    def reset_ids(self, env_ids):
        if len(env_ids) == 0:
            return

        self.resample_commands(env_ids)
        self.reset_dofs(env_ids)
        self.reset_states(env_ids)
        self.env_reset(env_ids)
        # buffer reset
        self.episode_length_buf[env_ids] = 0

        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            )
            self.episode_sums[key][env_ids] = 0.0

    def reset(self):
        env_ids = torch.arange(self.config.env.num_envs)
        print(len(env_ids))
        self.reset_ids(env_ids)
        obs, privileged_obs, _, _, _ = self.step(
            torch.zeros(
                self.num_envs, self.num_actions, device=self.device, requires_grad=False
            )
        )
        return obs, privileged_obs

    def env_reset(self, env_ids):
        if len(env_ids) == 0:
            return
        for i in env_ids:
            self.datas[i].reset(self.model)
            self.model.forward_kinematic(self.datas[i])

    def get_observation(self):
        return self.obs

    def _get_noise_scale_vec(self):
        noise_vec = torch.zeros_like(
            self.obs[0],
            device=self.device,
            requires_grad=False,
        )
        self.add_noise = self.config.noise.add_noise
        noise_scales = self.config.noise.noise_scales
        noise_level = self.config.noise.noise_level
        noise_vec[:3] = (
            noise_scales.lin_vel
            * noise_level
            * self.config.normalization.obs_scales.lin_vel
        )
        noise_vec[3:6] = (
            noise_scales.ang_vel
            * noise_level
            * self.config.normalization.obs_scales.ang_vel
        )
        noise_vec[6:9] = noise_scales.gravity * noise_level
        noise_vec[9:12] = 0.0
        noise_vec[12:24] = (
            noise_scales.dof_pos
            * noise_level
            * self.config.normalization.obs_scales.dof_pos
        )
        noise_vec[24:36] = (
            noise_scales.dof_vel
            * noise_level
            * self.config.normalization.obs_scales.dof_vel
        )
        noise_vec[36:48] = 0.0
        return noise_vec

    def compute_obs(self):
        # raise NotImplementedError("compute_obs() must be implemented for env")
        diff = self.dof_pos - self.default_angles
        self.obs[:, :3] = self.linear_vel * self.config.normalization.obs_scales.lin_vel
        self.obs[:, 3:6] = self.gyro * self.config.normalization.obs_scales.ang_vel
        self.obs[:, 6:9] = self.gravity
        self.obs[:, 9:21] = diff * self.config.normalization.obs_scales.dof_pos
        self.obs[:, 21:33] = self.dof_vel * self.config.normalization.obs_scales.dof_vel
        self.obs[:, 33:45] = self.actions
        self.obs[:, 45:48] = self.commands * self.commands_scale
        self.last_actions = self.actions
        if self.config.noise.add_noise:
            self.obs += (2 * torch.rand_like(self.obs) - 1) * self.noise_scale_vec

    def resample_commands(self, env_ids):
        commands = self.commands

        self.commands[env_ids, 0] = torch_rand_float(
            self.config.commands.ranges.lin_vel_x[0],
            self.config.commands.ranges.lin_vel_x[1],
            (len(env_ids), 1),
            device=self.device,
        ).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(
            self.config.commands.ranges.lin_vel_y[0],
            self.config.commands.ranges.lin_vel_y[1],
            (len(env_ids), 1),
            device=self.device,
        ).squeeze(1)

        self.commands[env_ids, 2] = torch_rand_float(
            self.config.commands.ranges.ang_vel_yaw[0],
            self.config.commands.ranges.ang_vel_yaw[1],
            (len(env_ids), 1),
            device=self.device,
        ).squeeze(1)
        # set small commands to zero
        self.commands[env_ids, :2] *= (
            torch.norm(self.commands[env_ids, :2], dim=1) > 0.2
        ).unsqueeze(1)
        # low filter
        self.commands = 0.8 * commands + self.commands * 0.2

    def _compute_torques(self, actions):
        # Compute torques from actions.
        # pd controller
        actions_scaled = actions * self.config.control.action_scale
        control_type = self.config.control.control_type
        self._sync_dof_data()
        if control_type == "P":
            torques = (
                self.kps * (actions_scaled + self.default_angles - self.dof_pos)
                - self.kds * self.dof_vel
            )
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _sync_dof_data(self):
        self.last_dof_vel[:] = self.dof_vel[:]
        for i in range(self.config.env.num_envs):
            self.dof_pos[i, :] = torch.from_numpy(
                self.bodys[i].get_joint_dof_pos(self.datas[i])
            )  # .to(self.device)
            self.dof_vel[i, :] = torch.from_numpy(
                self.bodys[i].get_joint_dof_vel(self.datas[i])
            )  # .to(self.device)

    def _prepare_reward_function(self):
        """Prepares a list of reward functions, whcih will be called to compute the total reward.
        Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale == 0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name == "termination":
                continue
            self.reward_names.append(name)
            name = "_reward_" + name
            self.reward_functions.append(getattr(self, name))
        # print("#################")
        # print(self.reward_scales)
        # print(self.reward_functions)
        # reward episode sums
        self.episode_sums = {
            name: torch.zeros(
                self.config.env.num_envs,
                dtype=torch.float,
                device=self.device,
                requires_grad=False,
            )
            for name in self.reward_scales.keys()
        }

    def _get_base_heights(self):
        return self.pose[:, 2]

    def compute_reward(self):
        """Compute rewards
        Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
        adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.0
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.config.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.0)
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew
        # print(self.rew_buf)

    # ------------ reward functions----------------
    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.square(self.linear_vel[:, 2])

    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.gyro[:, :2]), dim=1)

    def _reward_orientation(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.gravity[:, :2]), dim=1)

    # def _reward_base_height(self):
    #     # Penalize base height away from target
    #     base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1)
    #     return torch.square(base_height - self.cfg.rewards.base_height_target)

    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.torques), dim=1)

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(
            torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1
        )

    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    # def _reward_collision(self):
    #     # Penalize collisions on selected bodies
    #     return torch.sum(
    #         1.0 * (torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1
    #     )

    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf

    # def _reward_dof_pos_limits(self):
    #     # Penalize dof positions too close to the limit
    #     out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.0)  # lower limit
    #     out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.0)
    #     return torch.sum(out_of_limits, dim=1)

    # def _reward_dof_vel_limits(self):
    #     # Penalize dof velocities too close to the limit
    #     # clip to max error = 1 rad/s per joint to avoid huge penalties
    #     return torch.sum(
    #         (torch.abs(self.dof_vel) - self.dof_vel_limits * self.cfg.rewards.soft_dof_vel_limit).clip(
    #             min=0.0, max=1.0
    #         ),
    #         dim=1,
    #     )

    # def _reward_torque_limits(self):
    #     # penalize torques too close to the limit
    #     return torch.sum(
    #         (torch.abs(self.torques) - self.torque_limits * self.cfg.rewards.soft_torque_limit).clip(min=0.0), dim=1
    #     )

    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(
            torch.square(self.commands[:, :2] - self.linear_vel[:, :2]), dim=1
        )
        return torch.exp(-lin_vel_error / self.config.rewards.tracking_sigma)

    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw)
        ang_vel_error = torch.square(self.commands[:, 2] - self.gyro[:, 2])
        return torch.exp(-ang_vel_error / self.config.rewards.tracking_sigma)

    # def _reward_feet_air_time(self):
    #     # Reward long steps
    #     # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
    #     contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
    #     contact_filt = torch.logical_or(contact, self.last_contacts)
    #     self.last_contacts = contact
    #     first_contact = (self.feet_air_time > 0.0) * contact_filt
    #     self.feet_air_time += self.dt
    #     rew_airTime = torch.sum(
    #         (self.feet_air_time - 0.5) * first_contact, dim=1
    #     )  # reward only on first contact with the ground
    #     rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1  # no reward for zero command
    #     self.feet_air_time *= ~contact_filt
    #     return rew_airTime

    # def _reward_stumble(self):
    #     # Penalize feet hitting vertical surfaces
    #     return torch.any(
    #         torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2)
    #         > 5 * torch.abs(self.contact_forces[:, self.feet_indices, 2]),
    #         dim=1,
    #     )

    def _reward_stand_still(self):
        # Penalize motion at zero commands
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (
            torch.norm(self.commands[:, :2], dim=1) < 0.1
        )

    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = self._get_base_heights()
        return torch.square(base_height - self.config.rewards.base_height_target)

    # def _reward_feet_contact_forces(self):
    #     # penalize high contact forces
    #     return torch.sum(
    #         (
    #             torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) - self.cfg.rewards.max_contact_force
    #         ).clip(min=0.0),
    #         dim=1,
    #     )
