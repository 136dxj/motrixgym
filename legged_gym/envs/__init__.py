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

from legged_gym.envs.Berkeley_Humanoid.BH import BH_env
from legged_gym.envs.Berkeley_Humanoid.BH_config import BHCfg
from legged_gym.envs.Berkeley_Humanoid.BHA import BHA_env
from legged_gym.envs.Berkeley_Humanoid.BHA_config import BHACfg
from legged_gym.envs.go1.go1 import Go1_env
from legged_gym.envs.go1.go1_config import Go1Cfg
from legged_gym.envs.T1.T1 import T1_env
from legged_gym.envs.T1.T1_config import T1Cfg
from legged_gym.envs.base.legged_robot_config_multi import LeggedRobotMultiCfg
from legged_gym.envs.base.legged_robot_multi import Legged_Robot_Multi

# from legged_gym.envs.go1.go1_multi_torch_wrap import Go1_torch_env
from legged_gym.envs.go1.go1_multi_torch_config import Go1MultiTorchCfg

# from legged_gym.envs.base.legged_robot_config_torch import LeggedRobotTorchCfg
# from legged_gym.envs.base.legged_robot_torch import Legged_Robot_Torch
from legged_gym.envs.go1.go1_torch_config import Go1TorchCfg
from legged_gym.envs.go1.go1_torch import Go1_torch_env

from legged_gym.envs.go1.go1_train import Go1_train_env

# from legged_gym.envs.go1.go1_torch_config import Go1TorchCfg, Go1RoughCfgPPO
from legged_gym.envs.go1.go1_train_config import Go1TrainCfg, Go1TrainCfgPPO

from legged_gym.utils.task_registry import task_registry

task_registry.register("go1", Go1_env, Go1Cfg)
task_registry.register("T1", T1_env, T1Cfg)
task_registry.register("BHL", BH_env, BHCfg)
task_registry.register("BHA", BHA_env, BHACfg)
task_registry.register("go1_multi", Legged_Robot_Multi, LeggedRobotMultiCfg)
# task_registry.register("go1_multi_torch", Go1_torch_env, Go1MultiTorchCfg)
task_registry.register("go1_torch", Go1_torch_env, Go1TorchCfg)

task_registry.register_train("go1_train", Go1_train_env, Go1TrainCfg, Go1TrainCfgPPO)
