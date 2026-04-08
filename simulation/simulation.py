import random
import numpy as np
from dataclasses import dataclass

from deap import base, creator, tools

@dataclass
class DeapConfig:
    bounds: list[tuple[float, float]]
    param_names: list[str]


@dataclass
class GeneticConfig:
    deap_cfg: DeapConfig
    pop_size: int
    gen_count: int
    cxpb: float
    mutpb: float
    tournsize: int
    elite_count: int
    mut_sigma: float
    mut_indpb: float

@dataclass
class SimulationConfig:
    n: int
    l: float
    dt: float
    eq_steps: int
    prod_steps: int
    sample_period: int

@dataclass
class Config:
    gen_cfg: GeneticConfig
    sim_cfg: SimulationConfig

class Simulation2D:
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