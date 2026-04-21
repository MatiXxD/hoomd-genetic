# genetic_energy

Search for parameters of a 2D active-particle system that maximize the mean total energy. The search is driven by a genetic algorithm (DEAP); each fitness evaluation is a full MD simulation in HOOMD-Blue.

## What is being simulated

**System.** `N = 100` identical particles of type `A` in a square 2D cell of side `L = 20` with periodic boundaries. The initial configuration is a uniform grid with a random orientation per particle.

**Interactions.**
- **Lennard-Jones** (`epsilon = 1`, `sigma = 1`), cut at `r_cut = 2^(1/6)` in `shift` mode — i.e. the purely repulsive WCA potential. Particles behave as soft disks.
- **Active force** of magnitude `F_active`, directed along each particle's own orientation axis. This is the standard ABP (Active Brownian Particles) model — particles are self-propelled.

**Dynamics.** Langevin integrator for both translations and rotations:
- thermostat temperature `kT`;
- rotational friction `gamma_r = kT / D_r`, which gives rotational diffusion coefficient `D_r` (reorientation time `τ_r ≈ 1/D_r`).

Particle orientation drifts under rotational noise, the active force rotates with it — the result is persistent motion with persistence length `≈ F_active / (gamma_t · D_r)`.

**Run protocol.** Integration timestep `dt = 5e-4`. First `50 000` relaxation steps, then a `120 000`-step production run during which the total energy `E = E_kin + E_pot` is sampled every `2 000` steps. The fitness of an individual is the mean `E` over the production run.

## What is being optimized

Three parameters are searched:

| Parameter  | Range        | Meaning                                 |
|------------|--------------|-----------------------------------------|
| `F_active` | `[1, 60]`    | active force magnitude                  |
| `D_r`      | `[0.05, 5]`  | rotational diffusion coefficient        |
| `kT`       | `[0.05, 2]`  | thermostat temperature                  |

The goal is to maximize `<E>`. With large active force and slow reorientation (small `D_r`), particles keep ramming their neighbors and accumulate potential energy through WCA repulsion; high `kT` adds kinetic energy. The optimum is a trade-off between how hard particles press on each other and how quickly rotational noise scatters them apart.

## GA settings

Population 24, 30 generations, tournament selection (size 3), blend crossover (`cxpb = 0.6`, `alpha = 0.3`), Gaussian mutation clipped to `[0, 1]` (`mutpb = 0.4`, `sigma = 0.15`, `indpb = 0.5`), elitism of 2 individuals. Genes are stored as numbers in `[0, 1]` and linearly decoded to physical ranges.

## Running

```bash
python main.py
```

During the run the script prints a per-generation table with `E_max`, `E_avg`, `E_std` and the current best parameters; at the end — the final best triple `F_active / D_r / kT`.
