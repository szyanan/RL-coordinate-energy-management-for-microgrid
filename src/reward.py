class RewardEngine:
    """Computes step reward from action, microgrid state, and timeseries signal."""

    def compute_reward(self, microgrid, action, solar_irradiance, wind_speed, price, load):
        module_switches = action[:3]
        solar_strategy, wind_strategy, generator_strategy = action[3:6]
        grid_strategy = action[6]
        battery_strategy = action[7]

        microgrid.actions(module_switches, wind_speed)

        remaining_load = load
        sell_back_reward = 0
        battery_charge_input = 0

        dispatch_actions = [solar_strategy, wind_strategy, generator_strategy]
        inputs = [solar_irradiance, wind_speed, None]

        for module, dispatch_action, module_input in zip(
            microgrid.modules,
            dispatch_actions,
            inputs,
        ):
            if module is None:
                continue

            generated = module.energy_generated(module_input)
            if dispatch_action == 0:
                remaining_load -= generated
            elif dispatch_action == 1:
                sell_back_reward += generated * microgrid.sellback_price
            elif dispatch_action == 2:
                battery_charge_input += generated

        microgrid.battery.charge(battery_charge_input)
        remaining_load -= microgrid.battery.support_load(battery_strategy)
        remaining_load = max(0, remaining_load)

        purchased_energy_cost = 0
        if grid_strategy == 2:
            purchased_energy_cost += microgrid.battery.charge_full() * price

        purchased_energy_cost += microgrid.cost_of_energy_purchase(remaining_load, price)

        microgrid.purchase = remaining_load
        microgrid.sell_back = sell_back_reward / microgrid.sellback_price

        operational_cost = microgrid.operational_cost(solar_irradiance, wind_speed)
        return -(purchased_energy_cost + operational_cost - sell_back_reward)
