from stable_baselines3 import DQN, PPO

MODEL_DIR = "../models"


def create_ppo_model(env, tensorboard_log=None, verbose=1, seed=None):
    return PPO(
        "MlpPolicy",
        env,
        verbose=verbose,
        tensorboard_log=tensorboard_log,
        seed=seed,
    )


def create_dqn_model(env, verbose=1, seed=None):
    return DQN("MlpPolicy", env, verbose=verbose, seed=seed)


def _model_path(model_name):
    return f"{MODEL_DIR}/{model_name}"


def save_model(model, model_name):
    model.save(_model_path(model_name))


def load_model(model_name, algorithm):
    return algorithm.load(_model_path(model_name))
