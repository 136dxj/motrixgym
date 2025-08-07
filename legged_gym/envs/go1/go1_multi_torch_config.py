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

# from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg
from legged_gym.envs.base.legged_robot_config_multi import LeggedRobotMultiCfg


class Go1MultiTorchCfg(LeggedRobotMultiCfg):
    class sim(LeggedRobotMultiCfg.sim):
        dt = 0.005

    class env(LeggedRobotMultiCfg.env):
        num_envs = 16
        num_observations = 42
        space = 1

    class control(LeggedRobotMultiCfg.control):
        action_scale = 0.25
        decimation = 6
        stiffness = 80
        damping = 1

    class init_state(LeggedRobotMultiCfg.init_state):
        default_joint_angles = {  # = target angles [rad] when action = 0.0
            "FL_hip": 0.0,  # [rad]
            "RL_hip": 0.0,  # [rad]
            "FR_hip": -0.0,  # [rad]
            "RR_hip": -0.0,  # [rad]
            "FL_thigh": 0.9,  # [rad]
            "RL_thigh": 0.9,  # [rad]
            "FR_thigh": 0.9,  # [rad]
            "RR_thigh": 0.9,  # [rad]
            "FL_calf": -1.8,  # [rad]
            "RL_calf": -1.8,  # [rad]
            "FR_calf": -1.8,  # [rad]
            "RR_calf": -1.8,  # [rad]
        }

    class commands(LeggedRobotMultiCfg.commands):
        class ranges(LeggedRobotMultiCfg.commands.ranges):
            lin_vel_x = [-0, 2]
            lin_vel_y = [-1.0, 1.0]
            ang_vel_yaw = [-1, 1]

    class normalization(LeggedRobotMultiCfg.normalization):
        class obs_scales(LeggedRobotMultiCfg.normalization.obs_scales):
            lin_vel = 2
            ang_vel = 0.25
            dof_pos = 1
            dof_vel = 0.05

    class asset(LeggedRobotMultiCfg.asset):
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = [
            "trunk",
        ]
        ground = "floor"
