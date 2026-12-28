"""Settings: every number the builder uses, in one JSON file that can be changed without touching the code."""
from __future__ import annotations

import copy
import json
from importlib import resources
from pathlib import Path


def default_settings() -> dict:
    """The Earth-like settings that come with the package."""
    return json.loads(resources.files("planetwright").joinpath("data/earthlike.json").read_text(encoding="utf-8"))


def load_settings(source=None) -> dict:
    """The Earth-like settings with any changes laid over them.

    `source` is a dictionary or the path of a JSON file holding only what differs, for example
    {"planet": {"ocean_volume_m3": 1.0e18}}. A name the builder does not know is an error, so a typing slip is not ignored.
    """
    settings = default_settings()
    if source is None:
        return settings
    changes = source if isinstance(source, dict) else json.loads(Path(source).read_text(encoding="utf-8"))
    return _merged(settings, changes, "")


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
