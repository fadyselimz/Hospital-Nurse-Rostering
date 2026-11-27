import json
import numpy as np

SHIFT_NAMES = {0: "-", 1: "D", 2: "N", 3: "O"}  


def load_instance(path):
    with open(path) as f:
        inst = json.load(f)
    empty = np.zeros((inst["num_nurses"], inst["num_days"]), dtype=int)
    return inst, empty


def print_schedule(grid, inst):
    days = grid.shape[1]
    print("          " + " ".join(f"{d:>2}" for d in range(days)))
    for i, nurse in enumerate(inst["nurses"]):
        row = " ".join(f"{SHIFT_NAMES[v]:>2}" for v in grid[i])
        print(f"{nurse['name']:<9} {row}")