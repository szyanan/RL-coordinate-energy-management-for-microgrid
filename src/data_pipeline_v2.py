import csv
import os
from itertools import islice

import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
RESIDENTIAL_DIR = os.path.join(DATA_DIR, "residential")
PRICE_SCALE = 10

SOLAR_DF = pd.read_csv(os.path.join(DATA_DIR, "SolarIrradiance.csv"))
WIND_DF = pd.read_csv(os.path.join(DATA_DIR, "WindSpeed.csv"))
PRICE_DF = pd.read_csv(os.path.join(DATA_DIR, "rate_consumption_charge.csv"))


class TimeSeriesDataPipeline:
    """Provides sequential observations for the microgrid environment."""

    def __init__(self, household_count, price_scale=PRICE_SCALE):
        self.solar_series = SOLAR_DF.iloc[:, 3]
        self.wind_series = WIND_DF.iloc[:, 3]
        self.price_series = PRICE_DF.iloc[:, 4]
        self.total_load_series = self._build_total_load_series(household_count)
        self.price_scale = price_scale
        self.index = 0

    def reset(self):
        self.index = 0

    def is_complete(self):
        return self.index == len(self.solar_series) - 2

    def length(self):
        return len(self.solar_series) - 2

    def next_observation(self):
        idx = self.index
        self.index += 1
        return (
            self.solar_series[idx],
            self.wind_series[idx],
            self.price_series[idx] * self.price_scale,
            self.total_load_series[idx],
        )

    def _build_total_load_series(self, household_count):
        csv_files = [
            file_name
            for file_name in os.listdir(RESIDENTIAL_DIR)
            if file_name.endswith(".csv")
        ][:household_count]

        total_load = []
        horizon = len(WIND_DF)

        for file_name in csv_files:
            file_path = os.path.join(RESIDENTIAL_DIR, file_name)
            with open(file_path, "r") as csv_file:
                reader = csv.reader(csv_file)
                for idx, row in enumerate(islice(reader, 1, horizon + 1)):
                    value = float(row[1])
                    if idx == len(total_load):
                        total_load.append(value)
                    else:
                        total_load[idx] += value

        return total_load
