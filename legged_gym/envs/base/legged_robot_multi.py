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

# from legged_robot_config_multi import LeggedRobotMultiCfg
from legged_gym.envs.base.legged_robot_config_multi import LeggedRobotMultiCfg
from motrixsim import SceneData, load_model, step
from motrixsim.render import RenderApp


class Legged_Robot_Multi:
    def __init__(self, Cfg: LeggedRobotMultiCfg):
        self.config = Cfg
        self.env_init()
        self.render_init()
        self.buffer_init()

    def buffer_init(self):
        # init buffers
        k = False
        unified_stiffness = False
        unified_damping = False
        self.dof_pos = np.zeros((self.config.env.num_envs, self.config.env.num_actions), dtype=np.float32)
        self.dof_vel = np.zeros((self.config.env.num_envs, self.config.env.num_actions), dtype=np.float32)
        self.commands = np.zeros((self.config.env.num_envs, 3), dtype=np.float32)
        self.obs = np.zeros((self.config.env.num_envs, self.config.env.num_observations), dtype=np.float32)
        self.kps = np.ones(self.config.env.num_actions, dtype=np.float32)
        self.kds = np.ones(self.config.env.num_actions, dtype=np.float32)
        self.episode_length_buf = np.zeros(self.config.env.num_envs, dtype=np.int32)
        self.linear_vel = np.zeros((self.config.env.num_envs, 3), dtype=np.float32)
        self.gyro = np.zeros((self.config.env.num_envs, 3), dtype=np.float32)
        self.pose = np.zeros((self.config.env.num_envs, 7), dtype=np.float32)
        self.actions = np.zeros((self.config.env.num_envs, self.config.env.num_actions), dtype=np.float32)
        self.gravity = np.zeros((self.config.env.num_envs, 3), dtype=np.float32)
        self.joints = []
        names = self.model.joint_names
        for i in range(len(names)):
            self.joints.append(self.model.get_joint(names[i]))
        if type(self.config.control.stiffness) is int:
            self.kps = self.kps * self.config.control.stiffness
            self.kds = self.kds * self.config.control.damping
            k = True
        self.max_episode_length = self.config.sim.max_episode_length
        self.reset_buf = np.zeros(self.config.env.num_envs, dtype=np.bool)
        self.default_angles = np.zeros(self.config.env.num_actions, dtype=np.float32)
        found = False
        for i in range(self.model.num_actuators):
            for name in self.config.init_state.default_joint_angles.keys():
                # print(self.model.actuator_names[i])
                if name in self.model.actuator_names[i]:
                    self.default_angles[i] = self.config.init_state.default_joint_angles[name]
                    found = True
            if not found:
                self.default_angles[i] = self.config.init_state.default_joint_angles["default"]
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
        self.last_actions = np.zeros(self.config.env.num_actions, dtype=np.float16)
        # self.resample_commands(envids)
        self.torque_limits = self.config.control.torque_limits
        # self.rr = self.model.get_geom_index("trunk")
        # self.rr1 = self.model.get_geom_index("trunk1")
        # self.rr2 = self.model.get_geom_index("trunk2")
        # self.ground = self.model.get_geom_index("floor")  #########
        # self.cquery = self.model.get_contact_query(self.data)  #############
        # self._sync_dof_data()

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

        self.actions = actions
        for _ in range(self.config.control.decimation):
            self.torques = self._compute_torques(self.actions)
            for i in range(self.config.env.num_envs):
                self.datas[i].actuator_ctrls = self.torques[i]
                step(self.model, self.datas[i])
            # self.data.actuator_ctrls = self.torques
            # step(self.model, self.data)
        self.post_physics_step()
        self.compute_obs()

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
        # self.linear_vel = self.get_sensor_value(self.config.sensor.local_linvel)
        # self.get_linear_vel()
        # # self.gyro = self.get_sensor_value(self.config.sensor.gyro)
        # self.get_gyro()
        # # self.pose = self.body.get_pose(self.data)  ############
        # self.get_pose()
        # # inv_rotation = Rotation.from_quat(self.pose[3:7]).inv()  ###xyzw
        # self.gravity = inv_rotation.apply(np.array([0.0, 0.0, -1.0]))
        self.get_data()
        self._sync_dof_data()
        self._post_physics_step_callback()
        self.check_termination()
        env_ids = self.reset_buf.nonzero()[0]
        # print(env_ids)
        self.reset_ids(env_ids)

    def get_data(self):
        for i in range(self.config.env.num_envs):
            self.linear_vel[i] = self.model.get_sensor_value(self.config.sensor.local_linvel, self.datas[i])
            self.gyro[i] = self.model.get_sensor_value(self.config.sensor.gyro, self.datas[i])
            self.pose[i] = self.bodys[i].get_pose(self.datas[i])
            inv_rotation = Rotation.from_quat(self.pose[i, 3:7]).inv()
            self.gravity[i] = inv_rotation.apply(np.array([0.0, 0.0, -1.0]))

    def get_linear_vel(self):
        for i in range(self.config.env.num_envs):
            self.linear_vel[i] = self.model.get_sensor_value(self.config.sensor.local_linvel, self.datas[i])
        # sensor_value = self.model.get_sensor_value(sensor_name, self.data)
        # return sensor_value

    def get_gyro(self):
        for i in range(self.config.env.num_envs):
            self.gyro[i] = self.model.get_sensor_value(self.config.sensor.gyro, self.datas[i])

    def get_pose(self):
        for i in range(self.config.env.num_envs):
            self.pose[i] = self.bodys[i].get_pose(self.datas[i])

    def _post_physics_step_callback(self):
        """Callback called before computing terminations, rewards, and observations
        Default behaviour: Compute ang vel command based on target and heading,
        compute measured terrain heights and randomly push robots
        """
        env_ids = np.where(self.episode_length_buf % 100 == 0)[0]
        self.resample_commands(env_ids)

    def check_termination(self):
        """Check if environments need to be reset"""
        # self.terminated = self.is_fall()
        self.timed_out = self.episode_length_buf >= self.max_episode_length

        # self.reset_buf = self.terminated | self.timed_out
        self.reset_buf = self.timed_out
        # result = self.cquery.is_colliding([[self.ground, self.rr], [self.ground, self.rr1], [self.ground, self.rr2]])
        # print(result)

    def is_fall(self):
        rotation = Rotation.from_quat(self.pose[3:7])  # xyzw
        rotated_z_axis = rotation.apply(np.array([0.0, 0.0, 1.0]))
        thr = 0.3
        dot = np.dot(rotated_z_axis, np.array([0.0, 0.0, 1.0]))
        return dot < thr

    def reset_dofs(self, env_ids):
        # pass
        # self.model.set_joint_positions(self.data, self.tar_actions.reshape(12, 1).tolist())
        for j in env_ids:
            for i in range(self.config.env.num_actions):
                self.joints[i].set_dof_pos(self.datas[j], [self.default_angles[i]])

    def reset_states(self, env_ids):
        pass

    def reset_ids(self, env_ids):
        if len(env_ids) == 0:
            return
        # print(env_ids)

        self.resample_commands(env_ids)
        self.reset_dofs(env_ids)
        self.reset_states(env_ids)
        self.env_reset(env_ids)
        # buffer reset
        self.episode_length_buf[env_ids] = 0

    def reset(self):
        env_ids = np.arange(self.config.env.num_envs)
        # self.model.set_joint_positions(self.data, self.tar_actions.reshape(12, 1).tolist())
        print(len(env_ids))
        self.reset_ids(env_ids)

    def env_reset(self, env_ids):
        if len(env_ids) == 0:
            return
        # print(env_ids)
        for i in env_ids:
            self.datas[i].reset(self.model)
            self.model.forward_kinematic(self.datas[i])

    def get_observation(self):
        return self.obs

    def compute_obs(self):
        # raise NotImplementedError("compute_obs() must be implemented for env")
        # obs = np.zeros(self.config.env.num_observations, dtype=np.float16)
        diff = self.dof_pos - self.default_angles
        self.obs[:, :3] = self.linear_vel * self.config.normalization.obs_scales.lin_vel
        self.obs[:, 3:6] = self.gyro * self.config.normalization.obs_scales.ang_vel
        self.obs[:, 6:9] = self.gravity
        self.obs[:, 9:21] = diff
        self.obs[:, 21:33] = self.dof_vel
        self.obs[:, 33:45] = self.last_actions
        self.obs[:, 45:48] = self.commands
        self.last_actions = self.actions

    def resample_commands(self, envids):
        # x = (
        #     random.random() * (self.config.commands.ranges.lin_vel_x[1] - self.config.commands.ranges.lin_vel_x[0])
        #     - self.config.commands.ranges.lin_vel_x[1]
        # )
        # y = (
        #     random.random() * (self.config.commands.ranges.lin_vel_y[1] - self.config.commands.ranges.lin_vel_y[0])
        #     - self.config.commands.ranges.lin_vel_y[1]
        # )
        # rot = (
        #     random.random() * (self.config.commands.ranges.ang_vel_yaw[1] - self.config.commands.ranges.ang_vel_yaw[0])
        #     + self.config.commands.ranges.ang_vel_yaw[0]
        # )
        # v = np.array([x, y])
        # norm = v
        commands = self.commands
        self.commands[envids, 0] = (
            self.config.commands.ranges.lin_vel_x[1] - self.config.commands.ranges.lin_vel_x[0]
        ) * np.random.random(len(envids)) + self.config.commands.ranges.lin_vel_x[0]
        self.commands[envids, 1] = (
            self.config.commands.ranges.lin_vel_y[1] - self.config.commands.ranges.lin_vel_y[0]
        ) * np.random.random(len(envids)) + self.config.commands.ranges.lin_vel_y[0]
        self.commands[envids, 2] = (
            self.config.commands.ranges.ang_vel_yaw[1] - self.config.commands.ranges.ang_vel_yaw[0]
        ) * np.random.random(len(envids)) + self.config.commands.ranges.ang_vel_yaw[0]
        self.commands = 0.8 * commands + self.commands * 0.2
        # target_action = [
        #     norm[0] * self.config.normalization.obs_scales.lin_vel,
        #     norm[1] * self.config.normalization.obs_scales.lin_vel,
        #     rot * self.config.normalization.obs_scales.ang_vel,
        # ]
        # target_action = np.array(target_action)
        # target_action = target_action * 0.2 + self.commands * 0.8
        # return target_action

    def _compute_torques(self, actions):
        # Compute torques from actions.
        # pd controller
        actions_scaled = actions * self.config.control.action_scale
        control_type = self.config.control.control_type
        self._sync_dof_data()
        if control_type == "P":
            torques = self.kps * (actions_scaled + self.default_angles - self.dof_pos) - self.kds * self.dof_vel
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        return np.clip(torques, -self.torque_limits, self.torque_limits)

    def _sync_dof_data(self):
        for i in range(self.config.env.num_envs):
            self.dof_pos[i, :] = self.bodys[i].get_joint_dof_pos(self.datas[i])
            self.dof_vel[i, :] = self.bodys[i].get_joint_dof_vel(self.datas[i])
