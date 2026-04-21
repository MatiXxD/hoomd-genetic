from simulation.config import Config, DeapConfig, GeneticConfig, SimulationConfig
from simulation.simulation import Simulation


def setup_cfg() -> Config:
    """Set up the configuration for the simulation"""

    # config for genetic optimization
    deap_cfg = DeapConfig(
        ["F_active", "D_r", "kT"],
        [
            (1.0, 60.0),  # active force
            (0.05, 5.0),  # D_r
            (0.05, 2.0),  # kT
        ],
    )

    gen_cfg = GeneticConfig(
        deap_cfg=deap_cfg,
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
        is_gpu=False,
    )

    cfg = Config(gen_cfg, sim_cfg)

    return cfg


def run():
    """Run the simulation"""
    sim = Simulation(setup_cfg())
    sim.run()


if __name__ == "__main__":
    run()
