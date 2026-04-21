# HOOMD with Genetic Algorithm

This repository contains examples of molecular dynamics simulations built with
[HOOMD-Blue](https://hoomd-blue.readthedocs.io/) combined with parameter
optimization via a genetic algorithm ([DEAP](https://deap.readthedocs.io/)).
Each experiment searches for simulation parameters that maximize a chosen
objective (e.g. average system energy) by evolving a population of candidate
parameter sets across generations.

## Structure

Each experiment lives in its own directory at the repository root and follows
the same layout:

- `main.py` — entry point: builds a `Config` and runs the simulation.
- `simulation/config.py` — dataclasses describing the search space, GA
  hyperparameters, and HOOMD simulation parameters.
- `simulation/simulation.py` — DEAP toolbox setup, the GA loop, and the HOOMD
  molecular dynamics routine used for fitness evaluation.

Available experiments:

- [`genetic_energy/`](./genetic_energy) — 2D active-particle system; optimizes
  active force, rotational diffusion, and temperature to maximize the mean
  total energy during the production run.

## Requirements

- Python 3.10+
- `hoomd` 4.8.2
- `deap`
- `numpy`

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

`hoomd` must be installed separately (see the
[HOOMD-Blue installation guide](https://hoomd-blue.readthedocs.io/en/stable/installation.html)).

## Running an Experiment

```bash
cd genetic_energy
python main.py
```

There is no build step. Progress is printed per generation, showing the best
and average fitness of the current population.
