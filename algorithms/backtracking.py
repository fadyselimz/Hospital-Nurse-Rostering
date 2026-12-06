import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from common import load_instance, print_schedule
from evaluator import evaluate, SHIFT_CODES

OFF, DAY, NIGHT, ONCALL = 0, 1, 2, 3


class Backtracking:

    def __init__(self, inst, time_limit=60):
        self.inst = inst
        self.n = inst["num_nurses"]
        self.days = inst["num_days"]
        self.max_week = inst["rules"]["max_shifts_per_week"]
        self.max_nights = inst["rules"]["max_consecutive_nights"]
        self.demand = inst["demand"]
        self.time_limit = time_limit

        self.per_day = sum(self.demand.values())
        self.requests = [set(nurse["requests_off"]) for nurse in inst["nurses"]]

        self.shift_order = [NIGHT, DAY, ONCALL]
        self.shift_need = {
            DAY: self.demand["DAY"],
            NIGHT: self.demand["NIGHT"],
            ONCALL: self.demand["ONCALL"],
        }

        self.grid = np.zeros((self.n, self.days), dtype=int)
        self.week_count = np.zeros((self.n, (self.days + 6) // 7), dtype=int)
        self.total = np.zeros(self.n, dtype=int)

        self.nodes = 0
        self.backtracks = 0
        self.start = 0
        self.timed_out = False

    def can_assign(self, nurse, day, shift):
        
        if self.grid[nurse, day] != OFF:
            return False

        if shift == DAY and day > 0 and self.grid[nurse, day - 1] == NIGHT:
            return False

        if self.week_count[nurse, day // 7] >= self.max_week:
            return False
        return True

    def assign(self, nurse, day, shift):
        self.grid[nurse, day] = shift
        self.week_count[nurse, day // 7] += 1
        self.total[nurse] += 1

    def unassign(self, nurse, day, shift):
        self.grid[nurse, day] = OFF
        self.week_count[nurse, day // 7] -= 1
        self.total[nurse] -= 1

    def enough_capacity_left(self, day):
        
        week = day // 7
        for w in range(week, len(self.week_count[0])):
            first = max(day, w * 7)
            last = min(self.days, (w + 1) * 7)
            needed = (last - first) * self.per_day
            free = int((self.max_week - self.week_count[:, w]).sum())
            if free < needed:
                return False
        return True


    def candidates(self, day, shift):
        options = []
        for nurse in range(self.n):
            if not self.can_assign(nurse, day, shift):
                continue
            score = 0
            if day in self.requests[nurse]:
                score += 100
            if shift == NIGHT:
                run = self.consecutive_nights_before(nurse, day)
                if run >= self.max_nights:
                    score += 50
                score += run * 5
            score += int(self.total[nurse])
            options.append((score, nurse))
        options.sort()
        return [nurse for _, nurse in options]

    def consecutive_nights_before(self, nurse, day):
        run = 0
        d = day - 1
        while d >= 0 and self.grid[nurse, d] == NIGHT:
            run += 1
            d -= 1
        return run


    def build_slots(self):
        slots = []
        for day in range(self.days):
            for shift in self.shift_order:
                for _ in range(self.shift_need[shift]):
                    slots.append((day, shift))
        return slots

    def solve(self):
        self.start = time.time()
        self.slots = self.build_slots()
        self.last_chosen = [-1] * len(self.slots)
        ok = self.search(0)
        if ok:
            return self.grid.copy()
        return None

    def search(self, idx):
        if idx == len(self.slots):
            return True
        if time.time() - self.start > self.time_limit:
            self.timed_out = True
            return False

        day, shift = self.slots[idx]

        if idx == 0 or self.slots[idx - 1][0] != day:
            if not self.enough_capacity_left(day):
                return False

        same_group = idx > 0 and self.slots[idx - 1] == (day, shift)
        last_nurse = -1
        if same_group:
            last_nurse = self.last_chosen[idx - 1]

        for nurse in self.candidates(day, shift):
            if same_group and nurse <= last_nurse:
                continue
            self.nodes += 1
            self.assign(nurse, day, shift)
            self.last_chosen[idx] = nurse
            if self.search(idx + 1):
                return True
            self.unassign(nurse, day, shift)
            self.backtracks += 1
            if self.timed_out:
                return False
        return False


def solve(inst, time_limit=60):
    solver = Backtracking(inst, time_limit)
    grid = solver.solve()
    if grid is not None:
        status = "solved"
    elif solver.timed_out:
        status = "timeout"
    else:
        status = "infeasible"
    stats = {
        "status": status,
        "nodes": solver.nodes,
        "backtracks": solver.backtracks,
        "time": round(time.time() - solver.start, 4),
    }
    return grid, stats

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/small_1week.json"
    inst, _ = load_instance(path)
    grid, stats = solve(inst)
    if grid is None:
        print("No valid schedule found:", stats)
    else:
        print_schedule(grid, inst)
        hard, soft = evaluate(grid, inst)
        print(f"hard violations = {hard}, soft penalty = {soft}")
        print(stats)