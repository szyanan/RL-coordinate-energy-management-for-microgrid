import time

import numpy as np
from stable_baselines3 import DQN, PPO

from model import create_dqn_model, create_ppo_model, load_model, save_model

INFO_ROWS = 9


def train_ppo(env, timesteps, name):
    model = create_ppo_model(env)
    model.learn(total_timesteps=timesteps)
    save_model(model, name)


def train_dqn(env, timesteps, output_name="dqn_microgrid"):
    model = create_dqn_model(env)
    model.learn(total_timesteps=timesteps, log_interval=4)
    save_model(model, output_name)


def _rollout_episode(env, action_fn):
    observation, _ = env.reset()
    terminated = False
    total_reward = 0
    step_idx = 0
    info_matrix = np.zeros((INFO_ROWS, env.data_len()))

    while not terminated:
        action = action_fn(observation)
        observation, reward, terminated, _, info = env.step(action)
        total_reward += reward

        for row_idx, value in enumerate(info.values()):
            info_matrix[row_idx, step_idx] = value

        step_idx += 1

    average_reward = total_reward / step_idx
    return info_matrix, total_reward, average_reward


def test_model(env, model_name, method):
    model = load_model(model_name, method)
    info_matrix, total_reward, average_reward = _rollout_episode(
        env,
        lambda observation: model.predict(observation, deterministic=True)[0],
    )

    print(f"Testing {method.__name__} model: {model_name}")
    print(f"Average per hour:{average_reward} Total: {total_reward}")

    return info_matrix


def random_actor(env):
    info_matrix, total_reward, average_reward = _rollout_episode(
        env,
        lambda _: env.action_space.sample(),
    )

    print("random actor:")
    print(f"Average per hour:{average_reward} Total: {total_reward}")
    env.close()

    return info_matrix


def baseline_agent_ppo(env, timesteps, model_name=None):
    if model_name is None:
        model_name = f"PPO-h{env.households}-t{timesteps}"
    start_time = time.time()
    train_ppo(env, timesteps, model_name)
    elapsed_time = time.time() - start_time
    print(f"Time taken: {elapsed_time}")
    info_matrix = test_model(env, model_name, PPO)

    return info_matrix


def baseline_agent_dqn(env, timesteps, name):
    train_dqn(env, timesteps, name)
    return test_model(env, name, DQN)
