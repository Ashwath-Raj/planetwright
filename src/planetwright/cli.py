"""The command `planetwright`: one planet, from a seed to a folder of files."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import Refused, __version__, build_planet, render
from .coasts import coastlines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="planetwright", description="Build a plausible Earth-like planet from a seed.")
    parser.add_argument("seed", type=int, help="any whole number, zero or more; the same number gives the same planet")
    parser.add_argument("--level", type=int, default=6, help="detail, 3 to 9: 6 (the default) has cells 120 km apart, 7 has 60 km")
    parser.add_argument("--settings", type=Path, help="a JSON file with the settings to change")
    parser.add_argument("--out", type=Path, help="the folder to write to (default: planet-SEED)")
    parser.add_argument("--width", type=int, default=2048, help="the maps' width in pixels (default 2048)")
    parser.add_argument("--coasts", action="store_true", help="write the outline of coasts to coasts.geojson")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    if args.width < 16:
        parser.error("the width must be at least 16 pixels")
    print("Building planet %d. This takes a few seconds at level 6 and longer at finer levels." % args.seed)
    try:
        planet = build_planet(args.seed, args.level, args.settings)
    except Refused as refusal:
        print("Seed %d makes no planet: %s. Try another seed, or settings nearer the defaults." % (args.seed, refusal), file=sys.stderr)
        return 1
    except (OSError, ValueError) as problem:
        print("Error: %s" % problem, file=sys.stderr)
        return 2

    out = args.out or Path("planet-%d" % args.seed)
    out.mkdir(parents=True, exist_ok=True)
    render.write_png(out/"map.png", render.picture(planet, render.map_directions(args.width)))
    render.write_png(out/"globe.png", render.picture(planet, render.globe_directions(args.width//2)))
    grey, low, high = render.height_map(planet, args.width)
    render.write_png(out/"height.png", grey)
    planet.save(out/"planet.npz")
    summary = dict(planet.summary(), seed=args.seed, level=args.level, version=__version__, digest=planet.digest(),
                   height_map={"black_is_m": low, "white_is_m": high})
    (out/"summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Land covers %.0f%% of it, and its highest cell stands %.0f m above the sea." % (100*summary["land_share"], summary["highest_m"]))
    files = "map.png, globe.png, height.png, planet.npz"
    if args.coasts:
        (out/"coasts.geojson").write_text(json.dumps(coastlines(planet), allow_nan=False) + "\n", encoding="utf-8")
        files += ", coasts.geojson"
    print("Written to %s: %s and summary.json." % (out, files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
