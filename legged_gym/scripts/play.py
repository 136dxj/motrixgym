import torch

from legged_gym.envs import *
from legged_gym.utils import task_registry


def play(task):
    env = task_registry.make_env(name=task, headless=False)
    # env.num_envs =10
    train_cfg = task_registry.get_train_cfgs(name=task)
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=task, train_cfg=train_cfg)

    obs = env.get_observations()

    policy = ppo_runner.get_inference_policy(env.device)
    print(policy)
    with torch.no_grad():
        while True:
            actions = policy(obs.detach())
            obs, _, rews, dones, infos = env.step(actions)


if __name__ == "__main__":
    task = "go1_train"
    play(task)
