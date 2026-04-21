import random

import hoomd
import numpy as np
from deap import base, creator, tools

from .config import Config


class Simulation:
    def __init__(self, config: Config, seed: int = 1337):
        random.seed(seed)
        np.random.seed(seed)

        # save config
        self.cfg = config

        # setup device
        if self.cfg.sim_cfg.is_gpu:
            self._device = hoomd.device.GPU()
        else:
            self._device = hoomd.device.CPU()

        # setup deap
        self._setup_deap()

    def run(self):
        gcfg = self.cfg.gen_cfg

        pop = self._toolbox.population(n=gcfg.pop_size)
        hof = tools.HallOfFame(gcfg.elite_count)
        log = tools.Logbook()
        log.header = ["gen", "max", "avg", "std"]

        # start population
        print(f"Start population: {gcfg.pop_size}")
        fits = list(map(self._toolbox.evaluate, pop))
        for ind, f in zip(pop, fits):
            ind.fitness.values = f
        hof.update(pop)

        rec = self._stats.compile(pop)
        log.record(gen=0, **rec)

        # main loop
        hdr = (f"{'gen':>4} │ {'E_max':>11} │ {'E_avg':>11} │ "
               f"{'E_std':>9} │ best params")
        print(hdr)
        print("─" * len(hdr) + "──────────────")

        # helper func to print row
        def print_row(g, r):
            bp = self._decode_params(hof[0])
            print(
                f"{g:4d} │ {r['max']:11.3f} │ {r['avg']:11.3f} │ "
                f"{r['std']:9.3f} │ F={bp['F_active']:6.2f}  "
                f"Dr={bp['D_r']:.3f}  kT={bp['kT']:.3f}  "
            )

        print_row(0, rec)

        for gen in range(1, gcfg.gen_count + 1):
            offspring = self._toolbox.select(pop, gcfg.pop_size - gcfg.elite_count)
            offspring = list(map(self._toolbox.clone, offspring))

            for i in range(0, len(offspring) - 1, 2):
                if random.random() < gcfg.cxpb:
                    self._toolbox.mate(offspring[i], offspring[i + 1])
                    for child in (offspring[i], offspring[i + 1]):
                        child[:] = [max(0.0, min(1.0, g)) for g in child]
                        del child.fitness.values

            for mutant in offspring:
                if random.random() < gcfg.mutpb:
                    self._toolbox.mutate(mutant)
                    del mutant.fitness.values

            invalid = [ind for ind in offspring if not ind.fitness.valid]
            print(f"  gen {gen}: evals {len(invalid)} individuals")

            fits = list(map(self._toolbox.evaluate, invalid))
            for ind, f in zip(invalid, fits):
                ind.fitness.values = f

            elite = tools.selBest(pop, gcfg.elite_count)
            offspring.extend(self._toolbox.clone(e) for e in elite)

            pop[:] = offspring
            hof.update(pop)

            rec = self._stats.compile(pop)
            log.record(gen=gen, **rec)
            print_row(gen, rec)

        # print result
        best = self._decode_params(hof[0])
        E_best = hof[0].fitness.values[0]

        print()
        print("=" * 60)
        print("Genetic optimization finished")
        print(f"Best energy: {E_best:.4f}")
        print()
        print("Best params:")
        print(f"F_active = {best['F_active']:.4f}")
        print(f"D_r      = {best['D_r']:.4f}")
        print(f"kT       = {best['kT']:.4f}")
        print("=" * 60)

    def _setup_deap(self):
        gcfg = self.cfg.gen_cfg
        dcfg = gcfg.deap_cfg

        # validate some config values
        if len(dcfg.param_names) != len(dcfg.bounds) or len(dcfg.param_names) == 0:
            raise ValueError("Number of parameter names must match number of bounds")

        # prepare deap
        creator.create("FitnessMax", base.Fitness, weights=(+1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMax)

        self._toolbox = base.Toolbox()
        self._toolbox.register("gene", random.random)
        self._toolbox.register("individual",
                               tools.initRepeat, creator.Individual, self._toolbox.gene, n=len(dcfg.bounds))

        self._toolbox.register("population", tools.initRepeat, list, self._toolbox.individual)
        self._toolbox.register("select", tools.selTournament, tournsize=gcfg.tournsize)
        self._toolbox.register("mate", tools.cxBlend, alpha=0.3)

        self._toolbox.register("mutate", self._mutate_bounded)
        self._toolbox.register("evaluate", self._evaluate)

        self._stats = tools.Statistics(lambda ind: ind.fitness.values[0])
        self._stats.register("max", np.max)
        self._stats.register("avg", np.mean)
        self._stats.register("std", np.std)

    def _run_sim(self, params) -> float:
        scfg = self.cfg.sim_cfg

        # get params (decoded in the same order as deap_cfg.param_names)
        dcfg = self.cfg.gen_cfg.deap_cfg
        f_active, d_r, kt = (params[name] for name in dcfg.param_names)

        # create simulation
        sim = hoomd.Simulation(device=self._device, seed=random.randint(0, 2 ** 16))
        sim.create_state_from_snapshot(self._make_snapshot())

        # iterator + set up dynamics
        integrator = hoomd.md.Integrator(dt=scfg.dt)
        langevin = hoomd.md.methods.Langevin(filter=hoomd.filter.All(), kT=kt)
        gamma_r = kt / max(d_r, 1e-6)
        langevin.gamma_r["A"] = [gamma_r, gamma_r, gamma_r]
        integrator.methods.append(langevin)

        # set up forces
        nlist = hoomd.md.nlist.Cell(buffer=0.5)
        lj = hoomd.md.pair.LJ(nlist=nlist, mode="shift")
        lj.params[("A", "A")] = dict(epsilon=1.0, sigma=1.0)
        lj.r_cut[("A", "A")] = 2 ** (1.0 / 6.0)
        integrator.forces.append(lj)

        # active force
        active = hoomd.md.force.Active(filter=hoomd.filter.All())
        active.active_force["A"] = (f_active, 0, 0)
        active.active_torque["A"] = (0, 0, 0)
        integrator.forces.append(active)

        sim.operations.integrator = integrator

        # compute thermodynamics
        thermo = hoomd.md.compute.ThermodynamicQuantities(filter=hoomd.filter.All())
        sim.operations.computes.append(thermo)

        # relax system
        sim.run(scfg.eq_steps)

        # prod run
        energy = []

        steps_left = scfg.prod_steps
        while steps_left > 0:
            chunk = min(scfg.sample_period, steps_left)
            sim.run(chunk)
            steps_left -= chunk
            energy.append(thermo.kinetic_energy + thermo.potential_energy)

        avg_energy = float(np.mean(energy))
        del sim

        return avg_energy

    def _evaluate(self, individual):
        params = self._decode_params(individual)
        try:
            energy = self._run_sim(params)
        except Exception as e:
            print(f"Simulation failed: {e}")
            energy = -1e10
        return (energy,)

    def _mutate_bounded(self, individual):
        gcfg = self.cfg.gen_cfg
        for i in range(len(individual)):
            if random.random() < gcfg.mut_indpb:
                individual[i] += random.gauss(0, gcfg.mut_sigma)
                individual[i] = max(0.0, min(1.0, individual[i]))
        return (individual,)

    def _decode_params(self, individual):
        dcfg = self.cfg.gen_cfg.deap_cfg
        return {
            name: lo + gene * (hi - lo)
            for gene, (lo, hi), name in zip(individual, dcfg.bounds, dcfg.param_names)
        }

    def _make_snapshot(self):
        scfg = self.cfg.sim_cfg

        snap = hoomd.Snapshot()
        snap.configuration.box = [scfg.l, scfg.l, 0, 0, 0, 0]

        # set positions
        snap.particles.N = scfg.n
        snap.particles.types = ["A"]
        snap.particles.typeid[:] = [0] * scfg.n
        snap.particles.mass[:] = [1.0] * scfg.n
        snap.particles.moment_inertia[:] = [[0, 0, 1.0]] * scfg.n

        n_side = int(np.ceil(np.sqrt(scfg.n)))
        spacing = scfg.l / n_side
        pos = np.zeros((scfg.n, 3))

        idx = 0
        for ix in range(n_side):
            for iy in range(n_side):
                pos[idx, 0] = -scfg.l / 2 + (ix + 0.5) * spacing
                pos[idx, 1] = -scfg.l / 2 + (iy + 0.5) * spacing
                idx += 1

        snap.particles.position[:] = pos

        # set orientations
        theta = np.random.uniform(0, 2 * np.pi, scfg.n)
        ornt = np.zeros((scfg.n, 4))
        ornt[:, 0] = np.cos(theta / 2)
        ornt[:, 3] = np.sin(theta / 2)
        snap.particles.orientation[:] = ornt

        return snap
