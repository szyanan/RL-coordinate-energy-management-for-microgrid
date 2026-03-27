import os
import random

import numpy as np
import torch

from environment_v2 import create_default_environments_v2
from train import baseline_agent_dqn

TRAINING_STEPS = 100_000
SEED = 42
ORIGINAL_COST_PLOT_TITLE = "DQN Energy Generated with the original cost formula (100 Households)"
NEW_COST_PLOT_TITLE = "DQN Energy Generated with the new cost formula (100 Households)"

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
PLOTS_DIR = os.path.join(PROJECT_DIR, "plots")


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    from plotting import plot_energy

    set_global_seed(SEED)
    env_solar, env_full, env_full_new_formula = create_default_environments_v2(discrete=True)

    dqn_full = baseline_agent_dqn(
        env_full,
        TRAINING_STEPS,
        name=f"DQN-full-h{env_full.households}-t{TRAINING_STEPS}",
        seed=SEED,
    )
    dqn_new = baseline_agent_dqn(
        env_full_new_formula,
        TRAINING_STEPS,
        name=f"DQN-new-formula-h{env_full_new_formula.households}-t{TRAINING_STEPS}",
        seed=SEED,
    )

    plot_energy(
        env_solar,
        dqn_full,
        ORIGINAL_COST_PLOT_TITLE,
        save_path=os.path.join(PLOTS_DIR, "dqn_full_energy.png"),
    )
    plot_energy(
        env_solar,
        dqn_new,
        NEW_COST_PLOT_TITLE,
        save_path=os.path.join(PLOTS_DIR, "dqn_new_formula_energy.png"),
    )
