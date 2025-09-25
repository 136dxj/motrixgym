from legged_gym.envs import *
from legged_gym.utils import task_registry


def train(args):
    env = task_registry.make_env(name=task, headless=True)
    # env.headless = False
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=task)
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations)


if __name__ == "__main__":
    task = "go1_train"
    train(task)
