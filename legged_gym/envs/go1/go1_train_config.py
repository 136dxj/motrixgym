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
# from legged_gym.envs.base.legged_robot_config_multi import LeggedRobotMultiCfg
from legged_gym.envs.base.legged_robot_config_torch import LeggedRobotTorchCfg
from legged_gym.envs.base.legged_robot_config_torch import LeggedRobotCfgPPO


class Go1TrainCfg(LeggedRobotTorchCfg):
    class sim(LeggedRobotTorchCfg.sim):
        dt = 0.005

    class env(LeggedRobotTorchCfg.env):
        num_envs = 1024
        num_observations = 48
        space = 1

    class control(LeggedRobotTorchCfg.control):
        action_scale = 0.25
        decimation = 4
        stiffness = 20
        damping = 0.5

    class init_state(LeggedRobotTorchCfg.init_state):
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

    class commands(LeggedRobotTorchCfg.commands):
        class ranges(LeggedRobotTorchCfg.commands.ranges):
            lin_vel_x = [-0, 2]
            lin_vel_y = [-0.0, 0.0]
            ang_vel_yaw = [-1, 1]

    class normalization(LeggedRobotTorchCfg.normalization):
        class obs_scales(LeggedRobotTorchCfg.normalization.obs_scales):
            lin_vel = 2
            ang_vel = 0.25
            dof_pos = 1
            dof_vel = 0.05

    class asset(LeggedRobotTorchCfg.asset):
        foot_name = [
            "FR",
            "FL",
            "RR",
            "RL",
        ]
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = [
            "trunk",
        ]
        ground = "floor"

    class rewards(LeggedRobotTorchCfg.rewards):
        class scales(LeggedRobotTorchCfg.rewards.scales):
            feet_air_time = 2 * 0
            tracking_lin_vel = 1.5
            tracking_ang_vel = 0.5
            # torques = -0.0001
            dof_vel = -0.0
            # dof_acc = -2.5e-7
            # action_rate = -0.1
            base_height = -1 * 0
            feet_phase = 1

        base_height_target = 0.5


class Go1TrainCfgPPO(LeggedRobotCfgPPO):
    class policy(LeggedRobotCfgPPO.policy):
        actor_hidden_dims = [256, 128, 64]
        critic_hidden_dims = [256, 128, 64]

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01

    class runner(LeggedRobotCfgPPO.runner):
        run_name = ""
        experiment_name = "rough_go1"
