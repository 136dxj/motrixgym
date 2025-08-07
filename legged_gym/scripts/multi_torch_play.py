import numpy as np
import onnxruntime as ort
from legged_gym.addr import LEGGED_GYM_ENVS_DIR
import sys
import os
from legged_gym.envs import *
from legged_gym.utils import task_registry
import numpy as np
import onnxruntime as ort
from legged_gym.addr import LEGGED_GYM_ENVS_DIR
import time
import torch
from legged_gym.utils import runner

# policy_path = "/policy/go1/go1_policy.onnx"
path = "/home/motphys/AMP_for_hardware/logs/go2_amp_example/exported/policies/policy_1.pt"
policy = torch.jit.load(path)
policy.to("cuda")
task = "go1_torch"
env = task_registry.make_env(task)
env.reset()
actions = torch.zeros((env.config.env.num_envs, 12), dtype=torch.float32)


def step():
    global actions
    env.step(actions)
    obs = env.get_observation()
    obs = obs.to(device="cuda")
    actions = policy(obs)
    actions = actions[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]


runner.loop(policy_step=step, render=env.render, policy_dt=env.config.sim.dt * env.config.control.decimation)
