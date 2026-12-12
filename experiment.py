import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import load_instance
from evaluator import evaluate, cost
from algorithms.backtracking import solve as bt_solve
from algorithms.genetic import run_ga
from algorithms.memetic import run_ma

QUICK = "--quick" in sys.argv
DO_MAIN = "--effects-only" not in sys.argv
DO_EFFECTS = "--main-only" not in sys.argv
SEEDS = 2 if QUICK else 5
GENS = 60 if QUICK else 150
POP = 40 if QUICK else 60
LS_ITERS, LS_RATE = 100, 0.2
ELITE = 2  
DATASETS = ["small_1week", "medium_2week", "large_4week"]
COLORS = ["#eeeeee", "#f6c85f", "#3d5a80", "#ee6c4d"]
os.makedirs("results", exist_ok=True)


def gens_for_budget(evals, pop_size, elite=ELITE):
    """Approximate GA generations needed to use the same evaluation budget.

    A generational GA evaluates the initial population once, then pop_size - elite
    children per generation.
    """
    per_generation = pop_size - elite
    if per_generation <= 0:
        raise ValueError("pop_size must be greater than elite")
    return max(1, round((evals - pop_size) / per_generation))


def run_bt(inst, limit=30):
    grid, st = bt_solve(inst, limit)
    out = dict(st); out["grid"] = grid
    if grid is not None:
        out["hard"], out["soft"] = evaluate(grid, inst); out["cost"] = cost(grid, inst)
    return out


def roster_figure(grid, inst, title):
    fig, ax = plt.subplots(figsize=(11, max(3, 0.3 * grid.shape[0] + 1)))
    ax.imshow(grid, aspect="auto", cmap=ListedColormap(COLORS), vmin=0, vmax=3)
    ax.set_yticks(range(grid.shape[0]))
    ax.set_yticklabels([n["name"] + ("*" if n["level"] == "senior" else "") for n in inst["nurses"]], fontsize=7)
    ax.set_xticks(range(grid.shape[1])); ax.set_xticklabels(range(grid.shape[1]), fontsize=7)
    ax.set_xlabel("Day"); ax.set_title(title)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLORS[i]) for i in range(4)],
              labels=["OFF", "Day", "Night", "On-call"], loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    fig.tight_layout(); return fig


def generation_figure(histories, title, color="tab:blue"):
    """ONE algorithm across the generations: best cost (mean over seeds, min-max band) and population mean cost."""
    best = np.log10(np.array([h["best"] for h in histories]) + 1)
    mean = np.log10(np.array([h["mean"] for h in histories]).mean(0) + 1)
    x = np.arange(best.shape[1])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(x, best.mean(0), color=color, label="best cost (mean of seeds)")
    ax.fill_between(x, best.min(0), best.max(0), color=color, alpha=.2, label="min-max over seeds")
    ax.plot(x, mean, color="gray", ls="--", label="population mean cost")
    ax.set_xlabel("Generation"); ax.set_ylabel("log10(cost + 1)"); ax.set_title(title)
    ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); return fig


def convergence_figure(runs):
    """Overview: several algorithms together, per generation and per fitness evaluation."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, r in runs.items():
        y = np.log10(np.array(r["history"]["best"]) + 1)
        ax[0].plot(y, label=name); ax[1].plot(r["history"]["evals"], y, label=name)
    ax[0].set_xlabel("Generation"); ax[1].set_xlabel("Fitness evaluations")
    for a in ax:
        a.set_ylabel("log10(best cost + 1)"); a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); return fig


def main_comparison():
    print("Backtracking")
    rows = []
    for name in DATASETS:
        inst, _ = load_instance(f"data/{name}.json")
        r = run_bt(inst, limit=20)
        rows.append({"dataset": name, "status": r["status"], "nodes": r["nodes"], "backtracks": r["backtracks"],
                     "time_s": r["time"], "hard": r.get("hard"), "soft": r.get("soft")})
    bt = pd.DataFrame(rows); bt.to_csv("results/backtracking.csv", index=False); print(bt.to_string(index=False))


    rows, hist, example = [], {}, {}
    for name in DATASETS:
        inst, _ = load_instance(f"data/{name}.json")
        print(f"\n{name}")
        hist[name] = {"GA": [], "GA (equal evals)": [], "MA": []}
        rows_ds = []
        ga_runs = [run_ga(inst, POP, GENS, seed=s) for s in range(SEEDS)]
        ma_runs = [run_ma(inst, POP, GENS, ls_iters=LS_ITERS, ls_rate=LS_RATE, seed=s) for s in range(SEEDS)]


        ma_eval_budget = int(np.mean([r["evals"] for r in ma_runs]))
        equal_gens = gens_for_budget(ma_eval_budget, POP)
        ga_equal_runs = [run_ga(inst, POP, equal_gens, seed=s) for s in range(SEEDS)]

        for s in range(SEEDS):
            runs = {"GA": ga_runs[s], "GA (equal evals)": ga_equal_runs[s], "MA": ma_runs[s]}
            for a, r in runs.items():
                hist[name][a].append(r["history"])
                rows_ds.append({"dataset": name, "algo": a, "seed": s, "cost": r["cost"], "hard": r["hard"],
                                "soft": r["soft"], "time_s": round(r["time"], 1), "evals": r["evals"]})
            if s == 0:
                example[name] = runs
            print("  seed", s, {a: (r["hard"], r["soft"]) for a, r in runs.items()})
        rows += rows_ds
    res = pd.DataFrame(rows); res.to_csv("results/ga_vs_ma_runs.csv", index=False)
    summary = res.groupby(["dataset", "algo"])[["cost", "hard", "soft", "time_s", "evals"]].mean().round(1)
    summary.to_csv("results/ga_vs_ma_summary.csv"); print("\n", summary.to_string())

    for name in DATASETS:
        inst, _ = load_instance(f"data/{name}.json")
        generation_figure(hist[name]["GA"], f"GA across generations - {name}", "tab:blue").savefig(f"results/ga_generations_{name}.png", dpi=150)
        generation_figure(hist[name]["MA"], f"MA across generations - {name}", "tab:red").savefig(f"results/ma_generations_{name}.png", dpi=150)
        generation_figure(hist[name]["GA (equal evals)"], f"GA (equal evaluations) across generations - {name}", "tab:green").savefig(f"results/ga_equal_generations_{name}.png", dpi=150)
        convergence_figure(example[name]).savefig(f"results/convergence_{name}.png", dpi=150)
        roster_figure(example[name]["MA"]["grid"], inst, f"MA roster - {name}").savefig(f"results/roster_MA_{name}.png", dpi=150)
        plt.close("all")



EFFECT_DS = "large_4week"
E_SEEDS = 2 if QUICK else 3
E_GENS = 60 if QUICK else 400          
LS_GENS = 20 if QUICK else 80          
LS_POP = 40

GA_GROUPS = {
    "selection": [("tournament k=2", dict(selection="tournament", tournament_k=2)),
                  ("tournament k=3 (default)", dict(selection="tournament", tournament_k=3)),
                  ("tournament k=7", dict(selection="tournament", tournament_k=7)),
                  ("roulette wheel", dict(selection="roulette")),
                  ("rank", dict(selection="rank"))],
    "crossover": [("nurse rows (default)", dict(crossover_op="nurse_rows")),
                  ("uniform cell", dict(crossover_op="uniform_cell")),
                  ("day cut (1-point)", dict(crossover_op="day_cut"))],
    "mutation": [("mixed pm=0.01 (default)", dict(mutation_op="mixed", pm=0.01)),
                 ("cell only pm=0.002", dict(mutation_op="cell", pm=0.002)),
                 ("cell only pm=0.01", dict(mutation_op="cell", pm=0.01)),
                 ("cell only pm=0.03", dict(mutation_op="cell", pm=0.03)),
                 ("swap days", dict(mutation_op="swap_days")),
                 ("swap nurses", dict(mutation_op="swap_nurses"))],
    "population": [("pop 20", dict(pop_size=20)),
                   ("pop 60 (default)", dict(pop_size=60)),
                   ("pop 120", dict(pop_size=120)),
                   ("pop 20, equal evals", dict(pop_size=20, equal_evals=True)),
                   ("pop 120, equal evals", dict(pop_size=120, equal_evals=True))],
    "elitism": [("elite 0", dict(elite=0)),
                ("elite 2 (default)", dict(elite=2)),
                ("elite 6", dict(elite=6))],
    "survivors": [("generational + elitism 2 (default)", dict(survivor="generational", elite=2)),
                  ("(mu + lambda)", dict(survivor="mu_plus_lambda"))],
}
LS_CONFIGS = [("GA, no local search", "ga", dict()),
              ("GA, equal evals", "ga_eq", dict()),
              ("MA default (100 steps, 20%, k=4)", "ma_default", dict()),
              ("MA fill_k=1 (random candidate)", "ma", dict(fill_k=1)),
              ("MA fill_k=8", "ma", dict(fill_k=8)),
              ("MA ls_rate=0.1", "ma", dict(ls_rate=0.1)),
              ("MA ls_rate=0.5", "ma", dict(ls_rate=0.5)),
              ("MA ls_iters=30", "ma", dict(ls_iters=30)),
              ("MA ls_iters=200", "ma", dict(ls_iters=200))]


def effects_figure(group, rows, curves):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    names = [r["config"] for r in rows]
    y = [r["cost_mean"] for r in rows]; e = [r["cost_std"] for r in rows]
    bar_colors = ["tab:red" if r["hard_runs"] else "tab:blue" for r in rows]
    ax[0].barh(range(len(names)), y, xerr=e, color=bar_colors, alpha=.8)
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names, fontsize=8); ax[0].invert_yaxis()
    ax[0].set_xlabel("final cost = 1000 × hard + soft (mean ± std)"); ax[0].set_title(f"Effect of {group}")
    for n, h in curves.items():
        ax[1].plot(np.log10(np.array(h).mean(0) + 1), label=n)
    ax[1].set_xlabel("Generation"); ax[1].set_ylabel("log10(best cost + 1)"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    ax[1].set_title("convergence (mean of seeds)")
    fig.tight_layout(); return fig


def effects():
    inst, _ = load_instance(f"data/{EFFECT_DS}.json")
    all_rows = []
    for group, configs in GA_GROUPS.items():
        print(f"\nEffects: {group}")
        rows, curves = [], {}
        for label, opts in configs:
            runs = []
            for s in range(E_SEEDS):
                o = dict(opts)
                pop_size = o.pop("pop_size", POP)
                equal_evals = o.pop("equal_evals", False)
                elite = o.get("elite", ELITE)
                gens = o.pop("generations", E_GENS)
                if equal_evals:
                    reference_evals = POP + E_GENS * (POP - ELITE)
                    gens = gens_for_budget(reference_evals, pop_size, elite)
                runs.append(run_ga(inst, pop_size, gens, seed=s, **o))
            row = {"group": group, "config": label, "soft_mean": np.mean([r["soft"] for r in runs]),
                   "soft_std": np.std([r["soft"] for r in runs]), "hard_runs": int(sum(r["hard"] > 0 for r in runs)),
                   "cost_mean": np.mean([r["cost"] for r in runs]), "cost_std": np.std([r["cost"] for r in runs]),
                   "evals": int(np.mean([r["evals"] for r in runs])),
                   "time_s": round(np.mean([r["time"] for r in runs]), 1)}
            rows.append(row)
            if len(runs[0]["history"]["best"]) == E_GENS + 1:            
                curves[label] = [r["history"]["best"] for r in runs]
            print("  ", {k: (round(float(v), 1) if isinstance(v, (float, np.floating)) else v) for k, v in row.items() if k != "group"})
        effects_figure(group, rows, curves).savefig(f"results/effects_{group}.png", dpi=140); plt.close("all")
        all_rows += rows

    print("\nEffects: local search")
    rows, curves = [], {}

    ma_default_runs = [run_ma(inst, LS_POP, LS_GENS, seed=s) for s in range(E_SEEDS)]
    ma_eval_budget = int(np.mean([r["evals"] for r in ma_default_runs]))
    eq_gens = gens_for_budget(ma_eval_budget, LS_POP)

    for label, kind, opts in LS_CONFIGS:
        if kind == "ma_default":
            runs = ma_default_runs
        else:
            runs = []
            for s in range(E_SEEDS):
                if kind == "ga":
                    runs.append(run_ga(inst, LS_POP, LS_GENS, seed=s))
                elif kind == "ga_eq":
                    runs.append(run_ga(inst, LS_POP, eq_gens, seed=s))
                else:
                    runs.append(run_ma(inst, LS_POP, LS_GENS, seed=s, **opts))

        row = {"group": "local search", "config": label, "soft_mean": np.mean([r["soft"] for r in runs]),
               "soft_std": np.std([r["soft"] for r in runs]), "hard_runs": int(sum(r["hard"] > 0 for r in runs)),
               "cost_mean": np.mean([r["cost"] for r in runs]), "cost_std": np.std([r["cost"] for r in runs]),
               "evals": int(np.mean([r["evals"] for r in runs])),
               "time_s": round(np.mean([r["time"] for r in runs]), 1)}
        rows.append(row)
        if kind != "ga_eq":
            curves[label] = [r["history"]["best"] for r in runs]
        print("  ", {k: (round(float(v), 1) if isinstance(v, (float, np.floating)) else v) for k, v in row.items() if k != "group"})
    effects_figure("local search", rows, curves).savefig("results/effects_local_search.png", dpi=140); plt.close("all")
    all_rows += rows
    df = pd.DataFrame(all_rows).round(2); df.to_csv("results/effects.csv", index=False)
    print("\n", df.to_string(index=False))


if __name__ == "__main__":
    if DO_MAIN:
        main_comparison()
    if DO_EFFECTS:
        effects()
    print("\nDone -> ./results")

