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

from legged_gym.envs.base.legged_robot import Legged_Robot
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg
from legged_gym.envs.base.legged_robot_torch import Legged_Robot_Torch
from legged_gym.envs.base.legged_robot_config_torch import (
    LeggedRobotTorchCfg,
    LeggedRobotCfgPPO,
)
from legged_gym.rsl_rl.runners import OnPolicyRunner
from datetime import datetime
from typing import Tuple
from legged_gym.addr import LEGGED_GYM_ENVS_DIR
import os


def get_load_path(root, load_run=-1, checkpoint=-1):
    try:
        runs = os.listdir(root)
        # TODO sort by date to handle change of month
        runs.sort()
        if "exported" in runs:
            runs.remove("exported")
        last_run = os.path.join(root, runs[-1])
    except:
        raise ValueError("No runs in this directory: " + root)
    if load_run == -1:
        load_run = last_run
    else:
        load_run = os.path.join(root, load_run)

    if checkpoint == -1:
        models = [file for file in os.listdir(load_run) if "model" in file]
        models.sort(key=lambda m: "{0:0>15}".format(m))
        model = models[-1]
    else:
        model = "model_{}.pt".format(checkpoint)

    load_path = os.path.join(load_run, model)
    return load_path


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


class TaskRegistry:
    def __init__(self):
        self.task_classes = {}
        self.env_cfgs = {}
        self.train_cfgs = {}

    def register(self, name: str, task_class: Legged_Robot, env_cfg: LeggedRobotCfg):
        self.task_classes[name] = task_class
        self.env_cfgs[name] = env_cfg

    def register_train(
        self,
        name: str,
        task_class,
        env_cfg: LeggedRobotTorchCfg,
        train_cfg: LeggedRobotCfgPPO,
    ):
        self.task_classes[name] = task_class
        self.env_cfgs[name] = env_cfg
        self.train_cfgs[name] = train_cfg

    def get_task_class(self, name: str) -> Legged_Robot:
        return self.task_classes[name]

    def get_train_cfgs(self, name) -> LeggedRobotCfgPPO:
        train_cfg = self.train_cfgs[name]
        return train_cfg

    def get_cfgs(self, name) -> LeggedRobotCfg:
        env_cfg = self.env_cfgs[name]
        return env_cfg

    def make_env(self, name) -> Legged_Robot:
        if name in self.task_classes:
            task_class = self.get_task_class(name)
        else:
            raise ValueError(f"Task with name: {name} was not registered")

        env_cfg = self.get_cfgs(name)
        print(env_cfg)
        print(task_class)
        env = task_class(Cfg=env_cfg)
        return env

    def make_alg_runner(
        self, env, name=None, train_cfg=None, log_root="default"
    ) -> Tuple[OnPolicyRunner, LeggedRobotCfgPPO]:
        """Creates the training algorithm  either from a registered namme or from the provided config file.

        Args:
            env (isaacgym.VecTaskPython): The environment to train (TODO: remove from within the algorithm)
            name (string, optional): Name of a registered env. If None, the config file will be used instead. Defaults to None.
            args (Args, optional): Isaac Gym comand line arguments. If None get_args() will be called. Defaults to None.
            train_cfg (Dict, optional): Training config file. If None 'name' will be used to get the config file. Defaults to None.
            log_root (str, optional): Logging directory for Tensorboard. Set to 'None' to avoid logging (at test time for example).
                                      Logs will be saved in <log_root>/<date_time>_<run_name>. Defaults to "default"=<path_to_LEGGED_GYM>/logs/<experiment_name>.

        Raises:
            ValueError: Error if neither 'name' or 'train_cfg' are provided
            Warning: If both 'name' or 'train_cfg' are provided 'name' is ignored

        Returns:
            PPO: The created algorithm
            Dict: the corresponding config file
        """
        # # if no args passed get command line arguments
        # if args is None:
        #     args = get_args()
        # if config files are passed use them, otherwise load from the name
        if train_cfg is None:
            if name is None:
                raise ValueError("Either 'name' or 'train_cfg' must be not None")
            # load config files
            train_cfg = self.get_train_cfgs(name)
        else:
            if name is not None:
                print(f"'train_cfg' provided -> Ignoring 'name={name}'")
        # override cfg from args (if specified)
        # _, train_cfg = update_cfg_from_args(None, train_cfg, args)

        if log_root == "default":
            log_root = os.path.join(
                LEGGED_GYM_ENVS_DIR, "logs", train_cfg.runner.experiment_name
            )
            log_dir = os.path.join(
                log_root,
                datetime.now().strftime("%b%d_%H-%M-%S")
                + "_"
                + train_cfg.runner.run_name,
            )
        elif log_root is None:
            log_dir = None
        else:
            log_dir = os.path.join(
                log_root,
                datetime.now().strftime("%b%d_%H-%M-%S")
                + "_"
                + train_cfg.runner.run_name,
            )

        train_cfg_dict = class_to_dict(train_cfg)
        runner = OnPolicyRunner(env, train_cfg_dict, log_dir, device=train_cfg.device)
        # save resume path before creating a new log_dir
        resume = train_cfg.runner.resume
        if resume:
            # load previously trained model
            resume_path = get_load_path(
                log_root,
                load_run=train_cfg.runner.load_run,
                checkpoint=train_cfg.runner.checkpoint,
            )
            resume_path = log_root
            # resume_path = "/home/motphys/sim1/motphys-articulated-body/motrixsim-py/legged_gym/logs/rough_go1/Aug01_11-30-51_/model_500.pt"
            # resume_path = "/home/motphys/AMP_for_hardware/logs/go2_amp_example/exported/policies/policy_1.pt"
            # resume_path = "/home/motphys/sim1/motrixsim_gym/legged_gym/logs/rough_go1/Aug04_16-39-27_/model_100.pt"
            print(f"Loading model from: {resume_path}")
            runner.load(resume_path)
        return runner, train_cfg


# make global task registry
task_registry = TaskRegistry()
