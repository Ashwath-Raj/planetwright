"""The planets are those of the earlier program this package was rewritten from.

The digests match to the last bit on the kind of computer the reference was made on. Elsewhere the last digits of a sine
or a logarithm can differ, so there the planets are compared by their heights, to a metre.
"""
import json
from pathlib import Path

import numpy
import pytest
import scipy

from planetwright import build_planet

PLANETS = json.loads((Path(__file__).parent/"reference_planets.json").read_text(encoding="utf-8"))["planets"]
EXACT = (numpy.__version__, scipy.__version__) == ("2.2.6", "1.15.3")
ANY_VERSION = ("414074", "433950")      # their layouts have no ties, so every version of SciPy tried gives the same planet


@pytest.mark.parametrize("seed", PLANETS)
def test_same_planet_as_the_earlier_program(seed, request):
    if seed not in ANY_VERSION:
        if not request.config.getoption("--all-seeds"):
            pytest.skip("run with --all-seeds")
        if not EXACT:
            pytest.skip("needs numpy 2.2.6 and scipy 1.15.3")
    planet, wanted = build_planet(int(seed)), PLANETS[seed]
    if planet.digest() == wanted["digest"]:
        return
    summary = planet.summary()
    assert planet.sea_level_m == pytest.approx(wanted["sea_level_m"], abs=1.0)
    assert summary["land_share"] == pytest.approx(wanted["land_share"], abs=0.001)
    assert list(summary["heights_by_share_of_the_surface_m"].values()) == pytest.approx(wanted["heights_m"], abs=1.0)
