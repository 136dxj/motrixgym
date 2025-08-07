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


class Go1MultiCfg(LeggedRobotMultiCfg):
    class sim(LeggedRobotMultiCfg.sim):
        dt = 0.004

    class env(LeggedRobotMultiCfg.env):
        num_envs = 1024

    class control(LeggedRobotMultiCfg.control):
        action_scale = 0.5
        decimation = 10

    class init_state(LeggedRobotMultiCfg.init_state):
        default_joint_angles = {  # = target angles [rad] when action = 0.0
            "FL_hip": 0.1,  # [rad]
            "RL_hip": 0.1,  # [rad]
            "FR_hip": -0.1,  # [rad]
            "RR_hip": -0.1,  # [rad]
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
            lin_vel_x = [-2, 2]
            lin_vel_y = [-2, 2]
            ang_vel_yaw = [-1, 1]
