"""Step 3: where the continents are, and how thick their crust starts out.

Continents are carried by plates: a few plates are chosen as carriers, seeds are dropped on them, and each continent
grows round its seed, but only on its own plate, until together they cover the share of the planet asked for.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .sphere import FOUR_PI, Refused, angle, cap_radius, draw_waves, stream, unit, warped, wave_field


@dataclass(frozen=True)
class Continents:
    seeds: np.ndarray
    radii: np.ndarray
    owner: np.ndarray          # each seed's plate
    warp: list
    warp_amplitude: float
    edge: tuple
    edge_amplitude: float
    thickness_waves: tuple
    threshold: float = 0.0

    def level(self, points, plate):
        """How far inside a continent each point is: highest at the seeds, ragged at the edges, minus infinity off the carriers."""
        moved = warped(points, self.warp, self.warp_amplitude)
        out = np.empty(len(points))
        for start in range(0, len(points), 32768):
            part = slice(start, start + 32768)
            value = 1.0 - (angle(moved[part], self.seeds)/self.radii)**2
            out[part] = np.where(self.owner[None, :] == plate[part, None], value, -np.inf).max(axis=1)
        return out + self.edge_amplitude*wave_field(self.edge, points)

    def is_land_crust(self, points, plate):
        return self.level(points, plate) >= self.threshold


def draw_continents(seed, reference, plate, plate_count, spec, thickness_noise):
    share, fill = float(spec["share"]), float(spec["carrier_fill_bound"])
    if not (math.isfinite(share) and math.isfinite(fill) and 0.0 < share <= fill <= 1.0):
        raise ValueError("continents: need 0 < share <= carrier_fill_bound <= 1")
    points, area = reference.points, reference.area_m2
    rng = stream(seed, "continents")
    held = np.bincount(plate, weights=area, minlength=plate_count)

    # Carriers are drawn, large plates more often, until the continents would fill no more than `fill` of them.
    order = rng.choice(plate_count, size=plate_count, replace=False, p=held/held.sum())
    reached = np.cumsum(held[order])/held.sum()
    carriers = order[:min(len(order), int(np.searchsorted(reached, share/fill)) + 1)]
    total = max(int(spec["count"]), len(carriers))
    others = rng.choice(len(carriers), size=total - len(carriers), p=held[carriers]/held[carriers].sum())
    owner = np.concatenate([carriers, carriers[others]]).astype(np.int64)
    sizes = rng.dirichlet(np.full(total, float(spec["size_concentration"])))*share*FOUR_PI
    seeds = []
    for one in owner:
        cells = np.flatnonzero(plate == one)
        seeds.append(points[rng.choice(cells, p=area[cells]/area[cells].sum())])

    rng = stream(seed, "noise")
    drawn = dict(seeds=unit(np.array(seeds)), radii=cap_radius(sizes), owner=owner,
                 warp=[draw_waves(rng, spec["warp"]) for _ in range(3)], warp_amplitude=float(spec["warp"]["amplitude_rad"]),
                 edge=draw_waves(rng, spec["edge"]), edge_amplitude=float(spec["edge"]["amplitude"]),
                 thickness_waves=draw_waves(rng, thickness_noise))
    level = Continents(**drawn).level(points, plate)
    return Continents(**drawn, threshold=_threshold(level, area, share))


def _threshold(level, area, share):
    """The level above which the continents cover their share of the planet."""
    if not float(area[np.isfinite(level)].sum()/area.sum()) >= share:
        raise Refused("the plates that carry continents are too small for the continents' share")
    order = np.argsort(-level, kind="stable")
    threshold = float(level[order][min(len(level) - 1, int(np.searchsorted(np.cumsum(area[order])/area.sum(), share)))])
    if not np.isfinite(threshold):
        raise Refused("the plates that carry continents are too small for the continents' share")
    return threshold
