"""
Genetic Algorithm for Hospital Nurse Rostering
==============================================

Chromosome : a roster = matrix [nurse][day] -> shift
Shifts     : 0 = OFF, 1 = DAY, 2 = EVENING, 3 = NIGHT
Fitness    : weighted penalty (lower is better)
             - HARD constraints get a very large weight
             - SOFT constraints get small weights

Run:  python nurse_rostering_ga.py
Only the standard library is required.
"""

import random
from dataclasses import dataclass, field

OFF, DAY, EVE, NIGHT = 0, 1, 2, 3
SHIFT_NAMES = {OFF: "-", DAY: "D", EVE: "E", NIGHT: "N"}


# --------------------------------------------------------------------------
# Problem definition  (edit this section to match your project's data)
# --------------------------------------------------------------------------
@dataclass
class Problem:
    n_nurses: int = 12
    n_days: int = 14
    # minimum nurses required per shift, per day (same every day here)
    coverage: dict = field(default_factory=lambda: {DAY: 3, EVE: 2, NIGHT: 2})
    max_consecutive_work: int = 5
    min_shifts: int = 8          # per nurse over the horizon
    max_shifts: int = 11
    max_nights: int = 4          # per nurse over the horizon
    # nurse -> set of days they asked to be OFF
    requests_off: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.requests_off:
            rng = random.Random(1)
            for n in range(self.n_nurses):
                self.requests_off[n] = set(rng.sample(range(self.n_days), 2))


# --------------------------------------------------------------------------
# Fitness
# --------------------------------------------------------------------------
HARD = 1000
W = {
    "understaffed": HARD,        # hard: coverage below minimum
    "forbidden_seq": HARD,       # hard: NIGHT followed by DAY/EVE, EVE followed by DAY
    "max_consec": HARD,          # hard: too many working days in a row
    "min_shifts": 50,            # soft-ish: too few shifts
    "max_shifts": 50,            # soft-ish: too many shifts
    "max_nights": 30,            # soft: too many night shifts
    "request_off": 10,           # soft: nurse request ignored
    "overstaffed": 5,            # soft: wasteful coverage
    "fairness": 3,               # soft: spread in total shifts / weekends
}


def evaluate(roster, p: Problem):
    """Return (penalty, breakdown dict). Lower penalty = better roster."""
    b = {k: 0 for k in W}

    # coverage per day/shift
    for d in range(p.n_days):
        for s, need in p.coverage.items():
            have = sum(1 for n in range(p.n_nurses) if roster[n][d] == s)
            if have < need:
                b["understaffed"] += need - have
            elif have > need:
                b["overstaffed"] += have - need

    weekend_counts, totals = [], []
    for n in range(p.n_nurses):
        row = roster[n]
        total = sum(1 for x in row if x != OFF)
        nights = sum(1 for x in row if x == NIGHT)
        totals.append(total)
        weekend_counts.append(
            sum(1 for d in range(p.n_days) if d % 7 in (5, 6) and row[d] != OFF)
        )

        if total < p.min_shifts:
            b["min_shifts"] += p.min_shifts - total
        if total > p.max_shifts:
            b["max_shifts"] += total - p.max_shifts
        if nights > p.max_nights:
            b["max_nights"] += nights - p.max_nights

        # forbidden sequences (rest rules)
        for d in range(p.n_days - 1):
            a, c = row[d], row[d + 1]
            if (a == NIGHT and c in (DAY, EVE)) or (a == EVE and c == DAY):
                b["forbidden_seq"] += 1

        # consecutive working days
        run = 0
        for x in row:
            run = run + 1 if x != OFF else 0
            if run > p.max_consecutive_work:
                b["max_consec"] += 1

        # honoured requests
        for d in p.requests_off.get(n, ()):
            if row[d] != OFF:
                b["request_off"] += 1

    b["fairness"] = (max(totals) - min(totals)) + (
        max(weekend_counts) - min(weekend_counts)
    )

    penalty = sum(W[k] * v for k, v in b.items())
    return penalty, b


# --------------------------------------------------------------------------
# GA operators
# --------------------------------------------------------------------------
def random_roster(p: Problem, rng):
    """Biased init: ~65% of cells are working shifts."""
    return [
        [rng.choice((DAY, EVE, NIGHT)) if rng.random() < 0.65 else OFF
         for _ in range(p.n_days)]
        for _ in range(p.n_nurses)
    ]


def tournament(pop, fits, rng, k=4):
    idx = rng.sample(range(len(pop)), k)
    best = min(idx, key=lambda i: fits[i])
    return pop[best]


def crossover(a, b, p: Problem, rng):
    """Mix of row-crossover (keeps each nurse's pattern intact) and
    day-block crossover (keeps daily coverage intact)."""
    if rng.random() < 0.5:
        child = [list(a[n]) if rng.random() < 0.5 else list(b[n])
                 for n in range(p.n_nurses)]
    else:
        cut = rng.randint(1, p.n_days - 1)
        child = [a[n][:cut] + b[n][cut:] for n in range(p.n_nurses)]
    return child


def mutate(roster, p: Problem, rng, rate):
    for n in range(p.n_nurses):
        for d in range(p.n_days):
            if rng.random() < rate:
                roster[n][d] = rng.choice((OFF, DAY, EVE, NIGHT))
    # occasionally swap two nurses' shifts on one day (keeps coverage same)
    if rng.random() < 0.3:
        d = rng.randrange(p.n_days)
        n1, n2 = rng.sample(range(p.n_nurses), 2)
        roster[n1][d], roster[n2][d] = roster[n2][d], roster[n1][d]
    return roster


def repair(roster, p: Problem):
    """Cheap repair: remove forbidden sequences by turning the second shift
    into OFF. Keeps hard constraints from dominating the search."""
    for n in range(p.n_nurses):
        row = roster[n]
        for d in range(p.n_days - 1):
            a, c = row[d], row[d + 1]
            if (a == NIGHT and c in (DAY, EVE)) or (a == EVE and c == DAY):
                row[d + 1] = OFF
        run = 0
        for d in range(p.n_days):
            run = run + 1 if row[d] != OFF else 0
            if run > p.max_consecutive_work:
                row[d] = OFF
                run = 0
    return roster


def local_search(roster, p: Problem, rng, tries=40):
    """Light hill-climb on the best individual (memetic step)."""
    best_pen, _ = evaluate(roster, p)
    for _ in range(tries):
        n, d = rng.randrange(p.n_nurses), rng.randrange(p.n_days)
        old = roster[n][d]
        roster[n][d] = rng.choice([s for s in (OFF, DAY, EVE, NIGHT) if s != old])
        pen, _ = evaluate(roster, p)
        if pen < best_pen:
            best_pen = pen
        else:
            roster[n][d] = old
    return roster


# --------------------------------------------------------------------------
# Main GA loop
# --------------------------------------------------------------------------
def run_ga(p: Problem, pop_size=150, generations=400, elite=5,
           crossover_rate=0.85, mutation_rate=0.01, seed=42, verbose=True):
    rng = random.Random(seed)
    pop = [repair(random_roster(p, rng), p) for _ in range(pop_size)]
    history = []

    for gen in range(generations):
        fits = [evaluate(r, p)[0] for r in pop]
        ranked = sorted(range(pop_size), key=lambda i: fits[i])
        best = pop[ranked[0]]
        history.append(fits[ranked[0]])

        if verbose and (gen % 25 == 0 or gen == generations - 1):
            print(f"gen {gen:4d} | best penalty {fits[ranked[0]]:>8} "
                  f"| mean {sum(fits)/len(fits):>10.0f}")

        # elitism: carry the best forward unchanged
        new_pop = [[list(row) for row in pop[i]] for i in ranked[:elite]]

        while len(new_pop) < pop_size:
            pa, pb = tournament(pop, fits, rng), tournament(pop, fits, rng)
            child = (crossover(pa, pb, p, rng) if rng.random() < crossover_rate
                     else [list(r) for r in pa])
            child = mutate(child, p, rng, mutation_rate)
            new_pop.append(repair(child, p))

        # memetic step on the current champion
        new_pop[0] = local_search(new_pop[0], p, rng)
        pop = new_pop

        if history[-1] == 0:   # perfect roster
            break

    fits = [evaluate(r, p)[0] for r in pop]
    best = pop[min(range(pop_size), key=lambda i: fits[i])]
    return best, history


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def print_roster(roster, p: Problem):
    header = "Nurse | " + " ".join(f"{d+1:>2}" for d in range(p.n_days))
    print(header)
    print("-" * len(header))
    for n, row in enumerate(roster):
        cells = " ".join(f"{SHIFT_NAMES[x]:>2}" for x in row)
        total = sum(1 for x in row if x != OFF)
        print(f"N{n+1:<4} | {cells}   ({total} shifts)")


def report(roster, p: Problem):
    pen, b = evaluate(roster, p)
    print(f"\nTotal penalty: {pen}")
    for k, v in b.items():
        if v:
            kind = "HARD" if W[k] >= HARD else "soft"
            print(f"  {k:<14} {v:>3}  [{kind}]")
    hard_ok = all(b[k] == 0 for k in ("understaffed", "forbidden_seq", "max_consec"))
    print("Hard constraints satisfied:", "YES" if hard_ok else "NO")


if __name__ == "__main__":
    problem = Problem()
    best, hist = run_ga(problem)
    print()
    print_roster(best, problem)
    report(best, problem)
