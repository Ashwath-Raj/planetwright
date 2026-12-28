"""Step 6a: how high a column of crust and mantle stands.

Every column of the outer Earth weighs the same above some depth. So a column's height is found by setting its weight,
crust and cooler mantle together, against the weight of the column under a mid-ocean ridge, whose height is known.
The method follows Theunissen and others (2022); docs/SCIENCE.md has the details.
"""
from __future__ import annotations

import math
from importlib import resources

import numpy as np

from .sphere import Refused

_HEIGHT_RANGE_M = (-12000.0, 12000.0)
_DEPLETION_RANGE = (-90.0, 40.0)


class Ridge:
    """The weight of the column under a mid-ocean ridge, from the sea floor down, by a published density profile."""

    def __init__(self, columns):
        text = resources.files("planetwright").joinpath("data/ridge_density.txt").read_text(encoding="utf-8")
        self.density, self.depth = np.array([[float(v) for v in line.split()] for line in text.splitlines() if line.strip()]).T
        z, r = self.depth, self.density
        self.above = np.concatenate([[0.0], np.cumsum(0.5*(r[:-1] + r[1:])*np.diff(z))])
        self.correction = float(columns["correction_kg_m3"])
        self.low, self.high = float(columns["correction_from_m"]), float(columns["correction_to_m"])

    def __call__(self, depth):
        """The mass above `depth`, in kg for each square metre."""
        z, r = self.depth, self.density
        if not 0.0 <= depth <= z[-1]:
            raise Refused("a column reaches below the ridge's profile")
        i = min(int(np.searchsorted(z, depth, side="right")) - 1, len(z) - 2)
        r_at = r[i] + (r[i + 1] - r[i])*(depth - z[i])/(z[i + 1] - z[i])
        return float(self.above[i] + 0.5*(r[i] + r_at)*(depth - z[i]) + self.correction*max(0.0, min(self.high, depth) - self.low))


def _temperature_integral(x, k, upper, heat, moho, lower, qm):
    """The integral of temperature from the surface to depth x, for a crust whose top `upper` metres make `heat` W/m3 and
    whose lower part, down to `moho`, makes `lower`; `qm` is the heat flow from the mantle."""
    a = upper
    qa = qm + lower*(moho - a)
    if x <= a:
        return ((qa + heat*a)*x*x/2.0 - heat*x**3/6.0)/k
    ia = ((qa + heat*a)*a*a/2.0 - heat*a**3/6.0)/k
    ta = (qa*a + heat*a*a/2.0)/k
    if x <= moho:
        d = x - a
        return ia + ta*d + (qa*d*d/2.0 - lower*d**3/6.0)/k
    d = moho - a
    ih = ia + ta*d + (qa*d*d/2.0 - lower*d**3/6.0)/k
    th = ta + (qa*d - lower*d*d/2.0)/k
    return ih + th*(x - moho) + qm*(x - moho)**2/(2.0*k)


def _temperature_integral_thin(x, k, heat, moho, qm):
    """The same where the crust is thinner than its heat-rich upper part."""
    qs = qm + heat*moho
    qm = qs - heat*moho
    if x <= moho:
        return qs*x*x/(2.0*k) - heat*x**3/(6.0*k)
    at_moho = qs*moho/k - heat*moho*moho/(2.0*k)
    return qs*moho*moho/(2.0*k) - heat*moho**3/(6.0*k) + at_moho*(x - moho) + qm*(x - moho)**2/(2.0*k)


def _crust_density(crust, columns):
    low, high = (float(v) for v in columns["fit_range_m"])
    return float(columns["crust_reference_kg_m3"]) \
        + float(columns["crust_density_slope_kg_m3_per_km"])*(min(max(crust, low), high) - float(columns["crust_reference_m"]))/1000.0


def column_mass(crust, base, depletion, columns, density_shift=0.0):
    """The mass of a column down to `base`, the bottom of the cool outer mantle, allowing for the expansion of warm rock."""
    if not 0.0 < crust < base:
        raise Refused("a crust of %.0f m reaches the bottom of its column" % crust)
    k, heat = float(columns["conductivity_w_m_k"]), float(columns["heat_w_m3"])
    upper, lower = float(columns["heat_upper_crust_m"]), float(columns["heat_lower_crust_w_m3"])
    at_base = float(columns["potential_c"]) + float(columns["adiabat_c_per_m"])*base
    if crust <= upper:
        qm = k*(at_base - heat*crust*crust/(2.0*k))/base
        total = lambda x: _temperature_integral_thin(x, k, heat, crust, qm)  # noqa: E731
    else:
        qm = (k*at_base - heat*upper*upper/2.0 - lower*(crust*crust - upper*upper)/2.0)/base
        total = lambda x: _temperature_integral(x, k, upper, heat, crust, lower, qm)  # noqa: E731
    if not qm > 0.0:
        raise Refused("a column would need heat to flow down into the mantle")
    alpha = float(columns["alpha"])
    mean_crust = (total(crust) - total(0.0))/(crust - 0.0)
    mean_mantle = (total(base) - total(crust))/(base - crust)
    rock = (_crust_density(crust, columns) + density_shift)*(1.0 - alpha*mean_crust)*crust
    return rock + (float(columns["rho_slm0"]) + depletion)*(1.0 - alpha*mean_mantle)*(base - crust)


def _root(excess, low, high, width, what):
    """Where a falling function crosses zero, by halving."""
    if not excess(low) > 0.0 > excess(high):
        raise Refused("%s is outside the range searched" % what)
    for _ in range(200):
        middle = 0.5*(low + high)
        if excess(middle) > 0.0:
            low = middle
        else:
            high = middle
        if high - low < width:
            break
    return 0.5*(low + high)


def column_height(crust, base, depletion, columns, ridge, density_shift=0.0):
    """The height in metres of a column's top against the reference sea level, under water where it is negative."""
    mass = column_mass(crust, base, depletion, columns, density_shift)
    rho_w, ridge_water = float(columns["rho_water"]), float(columns["ridge_water_m"])

    def excess(e):
        return rho_w*ridge_water + ridge(base - ridge_water - e) - mass - rho_w*max(0.0, -e)
    return _root(excess, *_HEIGHT_RANGE_M, 1e-9, "a column's height")


def lithosphere_base(age_myr, columns):
    """The depth of the cool outer mantle's bottom under crust of an age: old crust has a deeper root."""
    return (float(columns["lithosphere_slope_km_per_myr"])*age_myr + float(columns["lithosphere_intercept_km"]))*1000.0


class ColumnTables:
    """Heights by crust thickness for each age class of stable crust, and for active crust (class number -1).

    The mantle root of each class is made as light as it must be for a crust of reference thickness to stand at one
    height whatever its age, as Earth's old and young continents do."""

    def __init__(self, columns):
        self.columns, self.ridge = columns, Ridge(columns)
        low, high, step = (float(v) for v in columns["table_m"])
        self.crust = np.arange(low, high + 0.5*step, step)
        reference = float(columns["reference_crust_m"])
        depletion = float(columns["reference_depletion"])
        target = column_height(reference, float(columns["reference_lithosphere_m"]), depletion, columns, self.ridge) \
            - float(columns["level_below_reference_m"])
        self.classes = sorted(columns["age_classes"], key=lambda c: float(c["mid_age_myr"]))
        self.base = [lithosphere_base(float(c["mid_age_myr"]), columns) for c in self.classes] + [lithosphere_base(0.0, columns)]
        self.depletion = [_root(lambda d: column_height(reference, z, d, columns, self.ridge) - target, *_DEPLETION_RANGE, 1e-11,
                                "the lightness of a mantle root") for z in self.base[:-1]] + [depletion]
        self.height = [np.array([self._or_nan(float(hc), z, d) for hc in self.crust]) for z, d in zip(self.base, self.depletion)]

    def _or_nan(self, crust, base, depletion):
        try:
            return column_height(crust, base, depletion, self.columns, self.ridge)
        except Refused:
            return math.nan

    def stable(self, crust, one):
        """The height of unstrained crust of a class: read from the table, or solved where the table has a kink at sea level."""
        base, table = self.base[one], self.height[one]
        if crust >= base or not self.crust[0] <= crust <= self.crust[-1]:
            raise Refused("a crust of %.0f m is outside what the columns can hold" % crust)
        i = min(int(np.searchsorted(self.crust, crust, side="right")) - 1, len(self.crust) - 2)
        low, high = table[i], table[i + 1]
        if math.isfinite(low) and math.isfinite(high) and (low >= 0.0) == (high >= 0.0):
            return low + (crust - self.crust[i])/(self.crust[i + 1] - self.crust[i])*(high - low)
        return column_height(crust, base, self.depletion[one], self.columns, self.ridge)

    def strained(self, before, after):
        """The height of crust that a belt has thickened or a rift thinned. It keeps its density. Under a belt the mantle
        below keeps its thickness; under a rift it is thinned with the crust."""
        c = self.columns
        shift = 0.0 + float(c["crust_density_slope_kg_m3_per_km"])*(self._held(before) - self._held(after))/1000.0
        active = self.base[-1]
        base = active*after/before if after <= before else after + (active - before)
        return column_height(after, base, float(c["reference_depletion"]), c, self.ridge, shift)

    def _held(self, crust):
        low, high = (float(v) for v in self.columns["fit_range_m"])
        return min(max(crust, low), high)


def stretched_height(height, beta, crust, age_myr, spec):
    """The height of crust stretched `beta` times when an ocean opened beside it `age_myr` ago (McKenzie 1978)."""
    a, t1, alpha = float(spec["a_m"]), float(spec["t1_c"]), float(spec["alpha"])
    rho_m, rho_c, rho_w = float(spec["rho_m"]), float(spec["rho_c"]), float(spec["rho_w"])
    if not beta >= 1.0:
        raise Refused("a margin's crust is thicker than the continent beside it")
    at_once = a*((rho_m - rho_c)*(crust/a)*(1.0 - alpha*t1*crust/(2.0*a)) - alpha*t1*rho_m/2.0)*(1.0 - 1.0/beta)/(rho_m*(1.0 - alpha*t1) - rho_w)
    e0 = 4.0*a*rho_m*alpha*t1/(math.pi**2*(rho_m - rho_w))
    tau = a*a/(math.pi**2*float(spec["kappa_m2_s"]))/float(spec["seconds_per_myr"])
    cooling = e0*(beta/math.pi)*math.sin(math.pi/beta)*(1.0 - math.exp(-age_myr/tau))
    rho_ast = rho_m*(1.0 - alpha*t1)
    dry = height if height >= 0.0 else height*(rho_ast - rho_w)/rho_ast
    e = dry - (at_once*(rho_ast - rho_w)/rho_ast + cooling*(rho_m - rho_w)/rho_m)
    return e if e >= 0.0 else e*rho_ast/(rho_ast - rho_w)
