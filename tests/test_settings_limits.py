import math

import numpy as np
import pytest

from planetwright import build_planet, default_settings, load_settings


def leaves(value, path=()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, path + (key,))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from leaves(item, path + (i,))
    elif isinstance(value, (int, float)):
        yield path


@pytest.mark.parametrize("bad", [0, -1, math.nan, math.inf])
def test_numeric_settings(bad):
    settings = default_settings()
    for path in leaves(settings):
        parent = settings
        for key in path[:-1]:
            parent = parent[key]
        key = path[-1]
        saved = parent[key]
        parent[key] = bad
        try:
            load_settings(settings)
        except ValueError as exc:
            assert str(exc)
        else:
            assert math.isfinite(bad), path
        finally:
            parent[key] = saved


@pytest.mark.parametrize("changes, name", [
    ({"relief": {"half_km": 0}}, "relief.half_km"),
    ({"margins": {"width_m": -5}}, "margins.width_m"),
    ({"sea_floor": {"sediment": {"predictor": {"coefficients": [1, 2]}}}}, "predictor.coefficients"),
    ({"columns": {"table_m": [5000, 95000, 0]}}, "columns.table_m"),
])
def test_bad_scales_and_lists(changes, name):
    with pytest.raises(ValueError, match=name):
        load_settings(changes)


def test_numpy_float_is_a_number():
    assert load_settings({"relief": {"half_km": np.float64(90.0)}})["relief"]["half_km"] == 90.0


@pytest.mark.parametrize("changes", [
    {"sea_floor": {"plateaus": {"count": 0}}},
    {"sea_floor": {"plateaus": {"height_m": 0}}},
    {"belts": {"trench": {"depth_m": 0}}},
    {"belts": {"arc": {"thickness_m": 0}}},
])
def test_zero_leaves_a_feature_out(changes):
    assert np.isfinite(build_planet(8, level=3, settings=changes).elevation_m).all()
