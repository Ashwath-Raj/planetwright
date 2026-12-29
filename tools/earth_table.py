"""Compare median planet measurements with the Earth values and limits in README.md."""
import argparse
import json
from pathlib import Path
from statistics import median

from planetwright import build_planet


def measures(summary):
    heights = summary["heights_by_share_of_the_surface_m"]
    return (100*summary["land_share"], heights["1%"], heights["50%"], heights["95%"], heights["99%"],
            summary["mean_sea_floor_age_myr"], summary["sea_floor_made_km2_per_yr"])


# Earth values and tolerances from the README comparison, in the units printed.
ROWS = [
    ("Land's share of the surface", 27.7, 4, "{:.1f}%", " points"),
    ("Lowest 1% of the surface lies below", -5863, 500, "{:,.0f} m", " m"),
    ("Middle height", -3300, 500, "{:,.0f} m", " m"),
    ("Highest 5% lies above", 1031, 500, "{:,.0f} m", " m"),
    ("Highest 1% lies above", 2301, 500, "{:,.0f} m", " m"),
    ("Mean age of the sea floor", 64, 15, "{:.0f} million years", ""),
    ("Sea floor made each year", 3.4, 1, "{:.1f} km²", ""),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    reference = Path(__file__).resolve().parents[1]/"tests"/"reference_planets.json"
    seeds = args.seeds or list(map(int, json.loads(reference.read_text(encoding="utf-8"))["planets"]))
    samples = [measures(build_planet(seed, settings=args.settings).summary()) for seed in seeds]
    print(f"| Measure | Earth | Middle of {len(samples)} planets | Range allowed |")
    print("|---|---|---|---|")
    outside = []
    for (name, earth, limit, fmt, unit), values in zip(ROWS, zip(*samples)):
        middle = median(values)
        if abs(middle - earth) > limit:
            outside.append(name)
        row = f"| {name} | {fmt.format(earth)} | {fmt.format(middle)} | ± {limit}{unit} |"
        print(row.replace("-", "−"))
    print()
    print("Outside the allowed range:", ", ".join(outside) or "none")


if __name__ == "__main__":
    main()
