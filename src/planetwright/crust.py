"""Step 4: what the plates' motions do to the crust: mountain belts, island arcs, ocean trenches and rifts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sphere import ARC, CONTINENTAL, CONVERGENT, DIVERGENT, OCEANIC, network, reach


@dataclass
class Crust:
    kind: np.ndarray           # oceanic, continental or arc
    thickness: np.ndarray      # m
    base: np.ndarray           # the thickness before belts and rifts
    strained: np.ndarray       # continental cells a belt or a rift has thickened or thinned
    trench: np.ndarray         # how far trenches lower the sea floor, m: zero or less


def _belt_sources(mesh, kind, age, boundary, belts):
    """The cells beside closing boundaries by what grows there, with a strength from 0 to 1 by how fast they close."""
    rate = float(belts["closing_for_ceiling_m_per_yr"])
    strength = np.minimum(1.0, np.maximum(-boundary.opening, 0.0)/rate)
    belt_strength = np.minimum(1.0, np.maximum(-boundary.closing_rate, 0.0)/rate)
    out = {role: ([], []) for role in ("collision", "andean", "arc", "trench")}

    def add(role, cell, value):
        out[role][0].append(cell)
        out[role][1].append(value)
    for i in np.flatnonzero(boundary.kind == CONVERGENT):
        a, b = mesh.faces[boundary.face[i]]
        if kind[a] == CONTINENTAL and kind[b] == CONTINENTAL:           # two continents: both sides crumple
            add("collision", a, belt_strength[i])
            add("collision", b, belt_strength[i])
        elif kind[a] != kind[b]:                                        # the sea floor goes under the continent
            over, under = (a, b) if kind[a] == CONTINENTAL else (b, a)
            add("andean", over, belt_strength[i])
            add("trench", under, strength[i])
        else:                                                           # the older sea floor goes under the younger
            older, younger = (a, b) if age[a] >= age[b] else (b, a)
            add("trench", older, strength[i])
            add("arc", younger, strength[i])
    return out


def _thickened(thickness, gain, profile, limit):
    """Crust thickened by up to `gain`, less the nearer it already is to `limit`."""
    if not 0.0 <= gain < limit/2.0:
        raise ValueError("a belt's ceiling must be below half the saturation thickness")
    out, low = thickness.copy(), thickness < limit
    out[low] = thickness[low] + gain*profile[low]*(1.0 - (thickness[low]/limit)**2)
    return out


def shape_crust(mesh, plate, kind, thickness, age, boundary, belts, oceanic_m):
    """The crust after the plates have worked on it. `kind` and `thickness` are not changed."""
    base, kind, thickness = thickness.copy(), kind.copy(), thickness.copy()
    trench = np.zeros(mesh.cells)
    same_plate = plate[mesh.faces[:, 0]] == plate[mesh.faces[:, 1]]
    both_continental = (kind[mesh.faces] == CONTINENTAL).all(axis=1)
    within_plates = network(mesh, same_plate)
    half_cell = 0.5*float(np.median(mesh.distance_m))                   # from the boundary to the cells beside it
    for role, (cells, strengths) in _belt_sources(mesh, kind, age, boundary, belts).items():
        if not cells:
            continue
        spec = belts[role]
        strongest = np.zeros(mesh.cells)
        np.maximum.at(strongest, np.array(cells, dtype=np.int64), np.array(strengths))
        distance, nearest = reach(within_plates, np.flatnonzero(strongest > 0.0))
        hit = nearest >= 0
        strength = np.zeros(mesh.cells)
        strength[hit] = strongest[nearest[hit]]
        if role != "arc":
            distance = distance + half_cell
        if role == "trench":
            near = hit & (distance < 4.0*spec["width_m"]) & (kind == OCEANIC)
            trench[near] = np.minimum(trench[near], -spec["depth_m"]*strength[near]*np.exp(-distance[near]/spec["width_m"]))
            continue
        profile = np.where(hit, np.clip(1.0 - (distance/spec["width_m"])**2, 0.0, None), 0.0)*strength
        if role == "arc":
            grown = oceanic_m + (spec["thickness_m"] - oceanic_m)*profile
            becomes = (kind == OCEANIC) & (profile > 0.0) & (grown - oceanic_m >= spec["least_gain_m"])
            thickness[becomes] = np.maximum(thickness[becomes], grown[becomes])
            kind[becomes] = ARC
        else:
            belt = (kind == CONTINENTAL) & (profile > 0.0)
            thickness[belt] = _thickened(thickness[belt], float(spec["ceiling_m"]), profile[belt], float(belts["saturation_m"]))

    after_belts = thickness.copy()
    a, b = mesh.faces[boundary.face].T
    rifts = (boundary.kind == DIVERGENT) & (kind[a] == CONTINENTAL) & (kind[b] == CONTINENTAL)
    if rifts.any():
        spec = belts["rift"]
        distance, _ = reach(network(mesh, both_continental & same_plate), np.concatenate([a[rifts], b[rifts]]))
        inside = (kind == CONTINENTAL) & (distance < spec["half_width_m"])
        thickness[inside] = np.minimum(thickness[inside], spec["thickness_m"]
                                       + (thickness[inside] - spec["thickness_m"])*distance[inside]/spec["half_width_m"])
    strained = (kind == CONTINENTAL) & ((after_belts != base) | (thickness != after_belts))
    return Crust(kind=kind, thickness=thickness, base=base, strained=strained, trench=trench)
