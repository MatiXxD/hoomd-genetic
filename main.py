from src.simulation import Simulation2D
from src.simulation import Config, GeneticConfig
from src.simulation.simulation import SimulationConfig


def setup_cfg() -> Config:
    """Set up the configuration for the simulation"""

    # config for genetic optimization
    gen_cfg = GeneticConfig(
        pop_size=24,
        gen_count=30,
        cxpb=0.6,
        mutpb=0.4,
        tournsize=3,
        elite_count=2,
        mut_sigma=0.15,
        mut_indpb=0.5,
    )

    # config for simulation
    sim_cfg = SimulationConfig(
        n=100,
        l=20.0,
        dt=5e-4,
        eq_steps=50_000,
        prod_steps=120_000,
        sample_period=2000,
    )

    cfg = Config(gen_cfg, sim_cfg)

    return cfg

def run():
    """Run the simulation"""

    cfg = setup_cfg()
    sim = Simulation2D(cfg)

if __name__ == "__main__":
    run()