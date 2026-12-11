import numpy as np
from algorithms.genetic import evolve

OFF, DAY, NIGHT, ONCALL = 0, 1, 2, 3


def local_search(grid, f, cost_fn, inst, iters, rng, fill_k=4):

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
            if gap[s_idx, day] > 0:                                 
                cand = np.where(grid[:, day] == OFF)[0]
                if len(cand) == 0:
                    cand = np.where(grid[:, day] != s)[0]
                if len(cand) == 0:
                    continue
                if len(cand) > fill_k:
                    cand = rng.choice(cand, fill_k, replace=False)
                best_i, best_c = None, None
                for i in cand:                                       
                    old = grid[i, day]; grid[i, day] = s
                    c = cost_fn(grid); grid[i, day] = old
                    if best_c is None or c < best_c:
                        best_i, best_c = i, c
                i = best_i; undo.append((i, day, grid[i, day])); grid[i, day] = s
            else:                                                   
                i = rng.choice(np.where(grid[:, day] == s)[0]); undo.append((i, day, grid[i, day])); grid[i, day] = OFF
        elif r < 0.8:                                               
            day = rng.integers(D); i, j = rng.integers(0, N, 2)
            if i == j or level[i] != level[j] or grid[i, day] == grid[j, day]:
                continue
            undo += [(i, day, grid[i, day]), (j, day, grid[j, day])]
            grid[i, day], grid[j, day] = grid[j, day], grid[i, day]
        else:                                                        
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
    def improve(child, f, cost_fn, rng):
        if rng.random() < ls_rate:                         
            return local_search(child, f, cost_fn, inst, ls_iters, rng, fill_k)
        return child, f
    return evolve(inst, pop_size=pop_size, generations=generations, improve=improve, **options)
    
if __name__ == "__main__":
    from common import load_instance, print_schedule

    datasets = [
        "data/small_1week.json",
        "data/medium_2week.json",
        "data/large_4week.json"
    ]

    for path in datasets:
        inst, _ = load_instance(path)

        result = run_ma(inst, seed=42)

        print("\n" + "=" * 50)
        print("MA Schedule:", path)
        print("=" * 50)

        print_schedule(result["grid"], inst)

        print("Cost:", result["cost"])
        print("Hard violations:", result["hard"])
        print("Soft penalty:", result["soft"])
