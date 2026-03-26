import os

from environment_v2 import create_default_environments_v2
from train import baseline_agent_ppo

TRAINING_STEPS = 100_000
ORIGINAL_COST_PLOT_TITLE = "Energy Generated with the original cost formula (100 Households)"
NEW_COST_PLOT_TITLE = "Energy Generated with the new cost formula (100 Households)"

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
PLOTS_DIR = os.path.join(PROJECT_DIR, "plots")


if __name__ == "__main__":
    from plotting import plot_energy

    env_solar, env_full, env_full_new_formula = create_default_environments_v2()

    ppo_full = baseline_agent_ppo(
        env_full,
        TRAINING_STEPS,
        model_name=f"PPO-full-h{env_full.households}-t{TRAINING_STEPS}",
    )
    ppo_new = baseline_agent_ppo(
        env_full_new_formula,
        TRAINING_STEPS,
        model_name=f"PPO-new-formula-h{env_full_new_formula.households}-t{TRAINING_STEPS}",
    )

    plot_energy(
        env_solar,
        ppo_full,
        ORIGINAL_COST_PLOT_TITLE,
        save_path=os.path.join(PLOTS_DIR, "ppo_full_energy.png"),
    )
    plot_energy(
        env_solar,
        ppo_new,
        NEW_COST_PLOT_TITLE,
        save_path=os.path.join(PLOTS_DIR, "ppo_new_formula_energy.png"),
    )
