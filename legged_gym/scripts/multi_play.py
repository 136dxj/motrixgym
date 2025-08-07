import numpy as np
import onnxruntime as ort
from legged_gym.addr import LEGGED_GYM_ENVS_DIR

import sys
import os
from legged_gym.envs import *
from legged_gym.utils import task_registry
import numpy as np

# import torch
import onnxruntime as ort
from legged_gym.addr import LEGGED_GYM_ENVS_DIR
import time

from legged_gym.utils import runner

policy_path = "/policy/go1/go1_policy.onnx"
task = "go1_multi"
env = task_registry.make_env(task)

env.reset()
session = ort.InferenceSession(LEGGED_GYM_ENVS_DIR + policy_path, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name
actions = np.zeros((env.config.env.num_envs, 12))


def step():
    global actions
    env.step(actions)
    obs = env.get_observation()
    # print(obs)
    for i in range(env.config.env.num_envs):
        input_data = obs[i].reshape(1, 48).astype(np.float32)
        outputs = session.run([output_name], {input_name: input_data})
        # Read actions from output
        actions[i] = outputs[0][0]


runner.loop(policy_step=step, render=env.render, policy_dt=env.config.sim.dt * env.config.control.decimation)
