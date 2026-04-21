from dataclasses import dataclass


@dataclass
class DeapConfig:
    param_names: list[str]
    bounds: list[tuple[float, float]]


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
    is_gpu: bool


@dataclass
class Config:
    gen_cfg: GeneticConfig
    sim_cfg: SimulationConfig
