import random

import numpy as np

from .config import Config


# from deap import base, creator, tools


class Simulation:
    def __init__(self, config: Config, seed: int = 1337):
        random.seed(seed)
        np.random.seed(seed)

        self.cfg = config

        self._setup_deap()

    def run(self):
        pass

    def _setup_deap(self):
        dcfg = self.cfg.gen_cfg.deap_cfg

        # validate some config values
        if len(dcfg.param_names) != len(dcfg.bounds) or len(dcfg.param_names) == 0:
            raise ValueError("Number of parameter names must match number of bounds")

        # prepare deap
        # TODO: продолжить тут
