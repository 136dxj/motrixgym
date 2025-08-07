import sys
import os
from legged_gym.envs import *
from legged_gym.utils import task_registry
import numpy as np
import torch
from legged_gym.addr import LEGGED_GYM_ENVS_DIR
import time


def play(task):
    env = task_registry.make_env(name=task)
    env.headless = False
    env.reset()
    train_cfg = task_registry.get_train_cfgs(name=task)
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env, name=task, train_cfg=train_cfg
    )

    obs = env.get_observations()

    policy = ppo_runner.get_inference_policy(env.device)
    print(policy)
    # path = "/home/motphys/AMP_for_hardware/logs/go2_amp_example/exported/policies/policy_1.pt"
    # policy = torch.jit.load(path)
    with torch.no_grad():
        while True:
            actions = policy(obs.detach())
            # actions = actions[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]
            time.sleep(env.config.sim.dt * env.config.control.decimation)
            obs, _, rews, dones, infos = env.step(actions)
            env.render()


if __name__ == "__main__":
    task = "go1_train"
    play(task)
