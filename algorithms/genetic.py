import time
import numpy as np
from evaluator import cost, evaluate


class Counter:

    def __init__(self, inst):
        self.inst, self.n = inst, 0

    def __call__(self, grid):
        self.n += 1
        return cost(grid, self.inst)


def random_individual(inst, rng):
    return rng.choice(4, size=(inst["num_nurses"], inst["num_days"]), p=[0.35, 0.25, 0.25, 0.15])



def tournament(fit, k, rng):

    P = len(fit)
    idx = rng.integers(0, P, (P, k))
    return idx[np.arange(P), np.argmin(fit[idx], axis=1)]


def roulette(fit, rng):

    w = fit.max() - fit + 1.0
    return rng.choice(len(fit), len(fit), p=w / w.sum())


def rank_selection(fit, rng):

    P = len(fit)
    ranks = np.empty(P)
    ranks[np.argsort(-fit)] = np.arange(P)     
    w = ranks + 1.0
    return rng.choice(P, P, p=w / w.sum())


def select_parents(kind, fit, k, rng):
    if kind == "tournament":
        return tournament(fit, k, rng)
    if kind == "roulette":
        return roulette(fit, rng)
    if kind == "rank":
        return rank_selection(fit, rng)
    raise ValueError(f"unknown selection: {kind}")



def crossover(a, b, rng):
    
    mask = rng.random(a.shape[0]) < 0.5
    return np.where(mask[:, None], a, b), np.where(mask[:, None], b, a)


def crossover_cell(a, b, rng):
   
    mask = rng.random(a.shape) < 0.5
    return np.where(mask, a, b), np.where(mask, b, a)


def crossover_day(a, b, rng):
    
    cut = rng.integers(1, a.shape[1])
    return np.hstack([a[:, :cut], b[:, cut:]]), np.hstack([b[:, :cut], a[:, cut:]])


CROSSOVERS = {"nurse_rows": crossover, "uniform_cell": crossover_cell, "day_cut": crossover_day}



def mutate(grid, pm, rng):
    
    m = rng.random(grid.shape) < pm
    grid[m] = rng.integers(0, 4, m.sum())
    if rng.random() < 0.2:
        i = rng.integers(grid.shape[0]); d1, d2 = rng.integers(0, grid.shape[1], 2)
        grid[i, d1], grid[i, d2] = grid[i, d2], grid[i, d1]
    return grid


def mutate_cell(grid, pm, rng):
  
    m = rng.random(grid.shape) < pm
    grid[m] = rng.integers(0, 4, m.sum())
    return grid


def mutate_swap_days(grid, pm, rng):
    
    for _ in range(max(1, rng.poisson(pm * grid.size / 2))):
        i = rng.integers(grid.shape[0]); d1, d2 = rng.integers(0, grid.shape[1], 2)
        grid[i, d1], grid[i, d2] = grid[i, d2], grid[i, d1]
    return grid


def mutate_swap_nurses(grid, pm, rng):
   
    for _ in range(max(1, rng.poisson(pm * grid.size / 2))):
        d = rng.integers(grid.shape[1]); i, j = rng.integers(0, grid.shape[0], 2)
        grid[i, d], grid[j, d] = grid[j, d], grid[i, d]
    return grid


MUTATIONS = {"mixed": mutate, "cell": mutate_cell, "swap_days": mutate_swap_days, "swap_nurses": mutate_swap_nurses}


def evolve(inst, pop_size=60, generations=200, pc=0.9, pm=0.01, tournament_k=3, elite=2,
           selection="tournament", crossover_op="nurse_rows", mutation_op="mixed",
           survivor="generational", improve=None, seed=0):
   
    t0 = time.time()                                         
    rng = np.random.default_rng(seed)
    cost_fn = Counter(inst)
    cross, mut = CROSSOVERS[crossover_op], MUTATIONS[mutation_op]
    pop = [random_individual(inst, rng) for _ in range(pop_size)]
    fit = np.array([cost_fn(p) for p in pop])
    hist = {"best": [], "mean": [], "evals": []}
    for _ in range(generations):
        hist["best"].append(float(fit.min())); hist["mean"].append(float(fit.mean())); hist["evals"].append(cost_fn.n)
        sel = select_parents(selection, fit, tournament_k, rng)
        n_children = pop_size - elite if survivor == "generational" else pop_size
        kids, kids_fit = [], []
        while len(kids) < n_children:
            a, b = pop[sel[rng.integers(pop_size)]], pop[sel[rng.integers(pop_size)]]
            c1, c2 = cross(a, b, rng) if rng.random() < pc else (a.copy(), b.copy())
            for c in (c1, c2):
                c = mut(c.copy(), pm, rng)
                f = cost_fn(c)
                if improve is not None:
                    c, f = improve(c, f, cost_fn, rng)
                kids.append(c); kids_fit.append(f)
                if len(kids) >= n_children:
                    break
        if survivor == "generational":
            order = np.argsort(fit)[:elite]
            pop = [pop[i].copy() for i in order] + kids
            fit = np.concatenate([fit[order], kids_fit]) if elite else np.array(kids_fit)
        elif survivor == "mu_plus_lambda":
            allp, allf = pop + kids, np.concatenate([fit, kids_fit])
            order = np.argsort(allf)[:pop_size]
            pop, fit = [allp[i] for i in order], allf[order]
        else:
            raise ValueError(f"unknown survivor policy: {survivor}")
    hist["best"].append(float(fit.min())); hist["mean"].append(float(fit.mean())); hist["evals"].append(cost_fn.n)  # final generation
    best = pop[int(np.argmin(fit))]
    hard, soft = evaluate(best, inst)
    return {"grid": best, "cost": float(fit.min()), "hard": hard, "soft": soft,
            "history": hist, "evals": cost_fn.n, "time": time.time() - t0}


def run_ga(inst, pop_size=60, generations=200, **options):
    return evolve(inst, pop_size=pop_size, generations=generations, **options)
    
if __name__ == "__main__":
    from common import load_instance, print_schedule

    datasets = [
        "data/small_1week.json",
        "data/medium_2week.json",
        "data/large_4week.json"
    ]

    for path in datasets:
        inst, _ = load_instance(path)

        result = run_ga(inst, seed=42)

        print("\n" + "=" * 50)
        print("GA Schedule:", path)
        print("=" * 50)

        print_schedule(result["grid"], inst)

        print("Cost:", result["cost"])
        print("Hard violations:", result["hard"])
        print("Soft penalty:", result["soft"])
