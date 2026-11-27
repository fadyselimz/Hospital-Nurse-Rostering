import json
import os
import random

SEED = 42
random_generator = random.Random(SEED)

SHIFTS = {
    "OFF": 0,
    "DAY": 1,
    "NIGHT": 2,
    "ONCALL": 3
}

CONFIGS = {
    "small_1week": {"nurses": 8, "days": 7, "demand": {"DAY": 2, "NIGHT": 1, "ONCALL": 1}},
    "medium_2week": {"nurses": 12, "days": 14, "demand": {"DAY": 3, "NIGHT": 2, "ONCALL": 1}},
    "large_4week": {"nurses": 20, "days": 28, "demand": {"DAY": 4, "NIGHT": 3, "ONCALL": 1}}
}

RULES = {
    "max_shifts_per_week": 5,
    "max_consecutive_nights": 2,
    "no_day_after_night": True
}


def make_instance(name, config, random_generator):
    nurses_count = config["nurses"]
    days_count = config["days"]

    nurses = []

    for i in range(nurses_count):
        nurse = {
            "id": i,
            "name": f"Nurse_{i + 1}",
            "level": "senior" if i % 3 == 0 else "junior",
            "requests_off": sorted(
                random_generator.sample(range(days_count), max(1, days_count // 5))
            )
        }

        nurses.append(nurse)

    capacity = nurses_count * RULES["max_shifts_per_week"] * (days_count // 7)

    demand = sum(config["demand"].values()) * days_count

    print(f"{name}: capacity={capacity}, demand={demand}, load={demand / capacity:.0%}")

    assert demand < capacity, f"{name} is impossible: demand exceeds capacity"

    return {
        "name": name,
        "num_nurses": nurses_count,
        "num_days": days_count,
        "shift_codes": SHIFTS,
        "demand": config["demand"],
        "rules": RULES,
        "nurses": nurses
    }

if __name__ == "__main__":

    os.makedirs("data", exist_ok=True)


    for name, config in CONFIGS.items():

        instance = make_instance(name, config, random_generator)

        with open(f"data/{name}.json", "w") as file:
            json.dump(instance, file, indent=2)

    print("Done! Files saved in data/ folder.")