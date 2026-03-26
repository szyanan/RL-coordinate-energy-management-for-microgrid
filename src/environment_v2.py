import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.data_pipeline_v2 import TimeSeriesDataPipeline
from src.microgrid import Microgrid
from src.modules.battery import Battery
from src.modules.generator import Generator
from src.modules.solar import SolarPV
from src.modules.wind import WindTurbine
from src.reward import RewardEngine

BATTERY_CONFIG = {
    "cost": 0.95,
    "capacity": 300,
    "soc_max": 0.95,
    "soc_min": 0.05,
    "efficiency": 0.99,
}

WIND_CONFIG = {
    "amount": 1,
    "cutin_windspeed": 3,
    "cutoff_windspeed": 11,
    "rated_windspeed": 7,
    "unit_operational_cost_wind": 0.085,
    "density_of_air": 1.225,
    "radius_wind_turbine_blade": 25,
    "average_wind_speed": 3.952,
    "power_coefficient": 0.593,
    "gearbox_transmission_efficiency": 0.95,
    "electrical_generator_efficiency": 0.95,
}

SOLAR_CONFIG = {
    "unit_operational_cost_solar": 0.15,
    "area_solarPV": 1400,
    "efficiency_solarPV": 0.2,
}

GENERATOR_CONFIG = {
    "amount": 1,
    "unit_operational_cost_generator": 0.55,
    "rated_output_power_generator": 600,
}


class MicrogridEnvV2(gym.Env):
    """Clean environment wrapper with separated data and reward pipelines."""

    def __init__(self, microgrid, household_count, discrete=False, data_pipeline=None, reward_engine=None):
        super().__init__()

        self.microgrid = microgrid
        self.data = data_pipeline or TimeSeriesDataPipeline(household_count)
        self.reward_engine = reward_engine or RewardEngine()
        self.discrete = discrete
        self.households = household_count

        self.n_actions = (2, 2, 2, 3, 3, 3, 3, 2)
        if discrete:
            self.action_space = spaces.Discrete(np.prod(self.n_actions))
        else:
            self.action_space = spaces.MultiDiscrete(list(self.n_actions))

        low = [0, 0, 0, 0, 0, 0, 0, 0]
        high = [1100, 20, 0.5, 250, 1, 1, 1, 1]
        self.observation_space = spaces.Box(np.array(low), np.array(high), dtype=np.float32)

        self.reward = 0
        self.observation = []

    def _decode_action(self, action):
        if self.discrete:
            mapping = tuple(np.ndindex(self.n_actions))
            return mapping[action]
        return action

    def step(self, action):
        decoded_action = self._decode_action(action)

        solar_irradiance = self.observation[0]
        wind_speed = self.observation[1]
        price = self.observation[2]
        load = self.observation[3]

        self.reward = self.reward_engine.compute_reward(
            microgrid=self.microgrid,
            action=decoded_action,
            solar_irradiance=solar_irradiance,
            wind_speed=wind_speed,
            price=price,
            load=load,
        )

        terminated = self.data.is_complete()
        info = self.get_info()
        self.observation = [*self.data.next_observation(), *self.microgrid.status()]

        return self.observation, self.reward, terminated, False, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.data.reset()
        self.microgrid.reset()

        self.observation = [*self.data.next_observation(), *self.microgrid.status()]
        return self.observation, self.get_info()

    def get_info(self):
        solar, wind, generator, sell_back, operational_cost = self.microgrid.get_info(
            self.observation[0],
            self.observation[1],
        )
        return {
            "iteration": self.data.index,
            "reward": self.reward,
            "solar_energy": solar,
            "wind_energy": wind,
            "generator_energy": generator,
            "sell_back": sell_back,
            "purchase": self.microgrid.purchase,
            "operational_cost": operational_cost,
        }

    def data_len(self):
        return self.data.length()


def _build_microgrid(*, include_wind, include_generator, new_cost_equation):
    return Microgrid(
        battery=Battery(**BATTERY_CONFIG),
        solar=SolarPV(**SOLAR_CONFIG),
        wind=WindTurbine(**WIND_CONFIG) if include_wind else None,
        generator=Generator(**GENERATOR_CONFIG) if include_generator else None,
        new_cost_equation=new_cost_equation,
    )


def create_default_environments_v2(households=100, discrete=False):
    microgrid_solar = _build_microgrid(
        include_wind=False,
        include_generator=False,
        new_cost_equation=False,
    )
    microgrid_full = _build_microgrid(
        include_wind=True,
        include_generator=True,
        new_cost_equation=False,
    )
    microgrid_new_formula = _build_microgrid(
        include_wind=True,
        include_generator=True,
        new_cost_equation=True,
    )

    env_solar = MicrogridEnvV2(microgrid_solar, households, discrete=discrete)
    env_full = MicrogridEnvV2(microgrid_full, households, discrete=discrete)
    env_full_new_formula = MicrogridEnvV2(microgrid_new_formula, households, discrete=discrete)

    return env_solar, env_full, env_full_new_formula
