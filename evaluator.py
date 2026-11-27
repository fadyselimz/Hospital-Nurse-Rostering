import numpy as np
HARD_WEIGHT = 1000
W_REQUEST, W_NIGHTS, W_FAIR, W_OVER = 5, 3, 2, 1
SHIFT_CODES = {"DAY": 1, "NIGHT": 2, "ONCALL": 3}

def evaluate(grid, inst):
    n, days = grid.shape
    demand = inst["demand"]
    max_week = inst["rules"]["max_shifts_per_week"]
    max_nights = inst["rules"]["max_consecutive_nights"]
    hard,soft = 0,0
    
    # H1 (missing staff) and S4 (over-staffing)
    for name, code in SHIFT_CODES.items():
        count = (grid == code).sum(axis=0)           
        hard += int(np.maximum(0, demand[name] - count).sum())
        soft += W_OVER * int(np.maximum(0, count - demand[name]).sum())

    # H2: Night one day, Day the next day
    hard += int(((grid[:, :-1] == 2) & (grid[:, 1:] == 1)).sum())

    # H3: more than max shifts in any week
    for start in range(0, days, 7):
        worked = (grid[:, start:start + 7] != 0).sum(axis=1)
        hard += int(np.maximum(0, worked - max_week).sum())

    # S1: working on a requested day off
    for nurse in inst["nurses"]:
        for d in nurse["requests_off"]:
            if grid[nurse["id"], d] != 0:
                soft += W_REQUEST

    # S2: nights beyond the 2nd in a row
    run = np.zeros(n, dtype=int)
    for d in range(days):
        run = (run + 1) * (grid[:, d] == 2)
        soft += W_NIGHTS * int((run > max_nights).sum())

    # S3: fairness (gap between busiest and least busy nurse)
    totals = (grid != 0).sum(axis=1)
    soft += W_FAIR * int(totals.max() - totals.min())

    return hard, soft


def cost(grid, inst):
    hard, soft = evaluate(grid, inst)
    return HARD_WEIGHT * hard + soft


def is_valid(grid, inst):
    return evaluate(grid, inst)[0] == 0