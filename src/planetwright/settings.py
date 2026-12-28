"""Settings: every number the builder uses, in one JSON file that can be changed without touching the code."""
from __future__ import annotations

import copy
import json
from importlib import resources
from pathlib import Path

from .sphere import FOUR_PI


def default_settings() -> dict:
    """The Earth-like settings that come with the package."""
    return json.loads(resources.files("planetwright").joinpath("data/earthlike.json").read_text(encoding="utf-8"))


def load_settings(source=None) -> dict:
    """The Earth-like settings with any changes laid over them.

    `source` is a dictionary or the path of a JSON file holding only what differs, for example
    {"planet": {"ocean_volume_m3": 1.0e18}}. A name the builder does not know is an error, so a typing slip is not ignored.
    """
    settings = default_settings()
    if source is not None:
        changes = source if isinstance(source, dict) else json.loads(Path(source).read_text(encoding="utf-8"))
        settings = _merged(settings, changes, "")
    _check_settings(settings)
    return settings


def _check_settings(settings):
    """Reject combinations that no choice of seed can fix, before building the mesh."""
    plates = settings["plates"]
    # The small-plate sampler draws all but the last plate, then gives it the remaining area.
    for key, minimum in (("large_count", 1), ("small_count", 2)):
        count = plates[key]
        if not float(count).is_integer() or count < minimum:
            raise ValueError("plates.%s must be a whole number of at least %d" % (key, minimum))

    large, small, share = plates["large_count"], plates["small_count"], plates["large_share"]
    # The smallest large plate cannot exceed the mean large area. Even that mean must beat the mean small area.
    if not large/(large + small) < share < 1.0:
        raise ValueError("plates.large_share must be below 1 and give each large plate more area on average "
                         "than each small one (check plates.large_count and plates.small_count)")
    mean_small = (1.0 - share)*FOUR_PI/small
    if not 0.0 < plates["smallest_sr"] < mean_small:
        raise ValueError("plates.smallest_sr must be positive and below the mean small plate area "
                         "set by plates.large_share and plates.small_count")

    continents = settings["continents"]
    if not 0.0 < continents["share"] <= continents["carrier_fill_bound"] <= 1.0:
        raise ValueError("need 0 < continents.share <= continents.carrier_fill_bound <= 1")

    belts = settings["belts"]
    for name in ("collision", "andean"):
        if not 0.0 <= belts[name]["ceiling_m"] < belts["saturation_m"]/2.0:
            raise ValueError("belts.%s.ceiling_m must be nonnegative and below half of belts.saturation_m" % name)


def _merged(base, changes, where):
    out = copy.deepcopy(base)
    for key, value in changes.items():
        name = where + key
        if key not in base:
            raise ValueError("unknown setting: %s" % name)
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError("setting %s must be a group of settings" % name)
            out[key] = _merged(base[key], value, name + ".")
        elif isinstance(base[key], (int, float)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("setting %s must be a number" % name)
            out[key] = value
        elif type(value) is not type(base[key]):
            raise ValueError("setting %s must be a %s" % (name, type(base[key]).__name__))
        else:
            out[key] = copy.deepcopy(value)
    return out
