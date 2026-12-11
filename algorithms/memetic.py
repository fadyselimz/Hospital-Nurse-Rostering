"""Memetic Algorithm = Genetic Algorithm + local search on the children.
The evolutionary loop is IMPORTED from genetic.py (evolve); this file only adds the local search."""
import numpy as np
from algorithms.genetic import evolve

OFF, DAY, NIGHT, ONCALL = 0, 1, 2, 3


def local_search(grid, f, cost_fn, inst, iters, rng, fill_k=4):
    """Hybrid local search: best-of-fill_k selection for staffing gaps, and non-worsening hill climbing for the rest.
       A move is kept only if the cost does not get worse (equal cost is accepted).
       (1) fill a staffing gap with the best of fill_k candidate nurses who are OFF that day (best = lowest cost),
           or release a nurse from an over-staffed shift,
       (2) swap the shifts of two nurses with the SAME level (senior/junior) on one day,
       (3) swap two days of a single nurse."""
    if fill_k < 1:
        raise ValueError("fill_k must be at least 1")
    d = inst["demand"]
    need = np.array([0, d["DAY"], d["NIGHT"], d["ONCALL"]])
    level = np.array([n["level"] == "senior" for n in inst["nurses"]])
    N, D = grid.shape
    for _ in range(iters):
        r = rng.random()
        undo = []
        if r < 0.4:
            cnt = np.stack([(grid == s).sum(0) for s in (DAY, NIGHT, ONCALL)])
            gap = need[1:, None] - cnt
            pos = np.argwhere(gap > 0) if rng.random() < 0.7 else np.argwhere(gap < 0)
            if len(pos) == 0:
                continue
            s_idx, day = pos[rng.integers(len(pos))]; s = s_idx + 1
            if gap[s_idx, day] > 0:                                  # fill the gap
                cand = np.where(grid[:, day] == OFF)[0]
                if len(cand) == 0:
                    cand = np.where(grid[:, day] != s)[0]
                if len(cand) == 0:
                    continue
                if len(cand) > fill_k:
                    cand = rng.choice(cand, fill_k, replace=False)
                best_i, best_c = None, None
                for i in cand:                                       # try each candidate, keep the best
                    old = grid[i, day]; grid[i, day] = s
                    c = cost_fn(grid); grid[i, day] = old
                    if best_c is None or c < best_c:
                        best_i, best_c = i, c
                i = best_i; undo.append((i, day, grid[i, day])); grid[i, day] = s
            else:                                                    # release surplus
                i = rng.choice(np.where(grid[:, day] == s)[0]); undo.append((i, day, grid[i, day])); grid[i, day] = OFF
        elif r < 0.8:                                                # swap two same-level nurses
            day = rng.integers(D); i, j = rng.integers(0, N, 2)
            if i == j or level[i] != level[j] or grid[i, day] == grid[j, day]:
                continue
            undo += [(i, day, grid[i, day]), (j, day, grid[j, day])]
            grid[i, day], grid[j, day] = grid[j, day], grid[i, day]
        else:                                                        # swap two days of one nurse
            i = rng.integers(N); d1, d2 = rng.integers(0, D, 2)
            if d1 == d2 or grid[i, d1] == grid[i, d2]:
                continue
            undo += [(i, d1, grid[i, d1]), (i, d2, grid[i, d2])]
            grid[i, d1], grid[i, d2] = grid[i, d2], grid[i, d1]
        f2 = cost_fn(grid)
        if f2 <= f:
            f = f2
        else:
            for i, day, old in reversed(undo):
                grid[i, day] = old
    return grid, f


def run_ma(inst, pop_size=60, generations=150, ls_iters=100, ls_rate=0.2, fill_k=4, **options):
    """Memetic Algorithm = the SAME evolutionary engine as the GA (genetic.evolve) + a local-search step.
       After mutation, a fraction `ls_rate` of the children is improved by local_search (Lamarckian).
       options: selection, crossover_op, mutation_op, survivor, elite, pm, pc, tournament_k, seed."""
    def improve(child, f, cost_fn, rng):
        if rng.random() < ls_rate:                         # <-- the only difference from the GA
            return local_search(child, f, cost_fn, inst, ls_iters, rng, fill_k)
        return child, f
    return evolve(inst, pop_size=pop_size, generations=generations, improve=improve, **options)
