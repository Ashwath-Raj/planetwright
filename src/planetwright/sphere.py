"""Small tools shared by every step: named random streams, smooth random fields, and distances on a sphere and a mesh."""
from __future__ import annotations

import hashlib
import math
import operator

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

FOUR_PI = 4.0*math.pi
OCEANIC, CONTINENTAL, ARC = 0, 1, 2              # the kinds of crust
CONVERGENT, TRANSFORM, DIVERGENT = -1, 0, 1      # the kinds of plate boundary
_BAND = 32768                                    # cells evaluated together, to hold memory down


class Refused(ValueError):
    """The rules could not make a planet from this seed and these settings. Nothing is repaired: try another seed."""


def whole_number(value) -> int | None:
    """Accept integer indices, including NumPy integers, but never booleans."""
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        return operator.index(value)
    except TypeError:
        return None


def checked_seed(seed) -> int:
    seed = whole_number(seed)
    if seed is None or seed < 0:
        raise ValueError("a seed must be a whole number, zero or more")
    return seed


def stream(seed: int, name: str) -> np.random.Generator:
    """An independent random stream for one part of the planet, so that changing one part leaves the others alone."""
    seed = checked_seed(seed)
    key = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, key])))


def unit(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    return vectors/np.linalg.norm(vectors, axis=-1, keepdims=True)


def angle(points, centres):
    """The angles between every point and every centre, in radians."""
    return np.arccos(np.clip(points @ centres.T, -1.0, 1.0))


def cap_radius(area_sr):
    """The angular radius of a round cap of a given area on the unit sphere."""
    return np.arccos(np.clip(1.0 - np.asarray(area_sr, dtype=np.float64)/(2.0*np.pi), -1.0, 1.0))


# Smooth random fields: sums of plane waves read on the sphere, so they do not depend on the mesh.

def draw_waves(rng, spec):
    """Waves in random directions, their wavenumbers spread evenly in the logarithm between `lowest` and `highest`
    waves across the radius, weaker at shorter lengths by `slope`. The field they sum to has a spread of about one."""
    count = int(spec["waves"])
    directions = unit(rng.normal(size=(count, 3)))
    k = 2.0*np.pi*spec["lowest"]*(spec["highest"]/spec["lowest"])**rng.random(count)
    phase = rng.uniform(0.0, 2.0*np.pi, count)
    amplitude = k**(-float(spec["slope"]))
    amplitude *= math.sqrt(2.0/float((amplitude**2).sum()))
    return directions, k, phase, amplitude


def wave_field(waves, points):
    directions, k, phase, amplitude = waves
    out = np.empty(len(points))
    for start in range(0, len(points), _BAND):
        part = slice(start, start + _BAND)
        out[part] = (np.cos((points[part] @ directions.T)*k + phase)*amplitude).sum(axis=1)
    return out


def warped(points, three_waves, amplitude_rad):
    """Points pushed about the sphere by three smooth fields, which makes straight edges wander."""
    shift = np.stack([wave_field(one, points) for one in three_waves], axis=1)
    shift -= (shift*points).sum(axis=1, keepdims=True)*points
    return unit(points + amplitude_rad*shift)


# Distances

def nearest_face_km(mesh, faces, cells):
    """The distance in km from each of `cells` to the middle of the nearest of `faces`; infinite where there is none."""
    if len(faces) == 0:
        return np.full(len(cells), np.inf)
    pairs = mesh.faces[faces]
    middles = mesh.points[pairs[:, 0]] + mesh.points[pairs[:, 1]]
    middles = middles/np.linalg.norm(middles, axis=1)[:, None]
    return arc_km(cKDTree(middles).query(mesh.points[cells])[0], mesh.radius_m)


def arc_km(chord, radius_m):
    """The distance along the surface between points a straight-line `chord` apart on the unit sphere."""
    return 2.0*np.arcsin(np.clip(chord/2.0, 0.0, 1.0))*radius_m/1000.0


def network(mesh, keep):
    """The mesh as a graph of cells joined across the faces in `keep`."""
    a, b = mesh.faces[keep].T
    weight = mesh.distance_m[keep]
    return csr_matrix((np.concatenate([weight, weight]), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(mesh.cells, mesh.cells))


def reach(graph, sources):
    """The distance along a graph from the nearest source to every node, and which source that is (-1 for none).
    Where several sources are equally near, the one with the lowest number is taken, whatever order they were found in."""
    total = graph.shape[0]
    sources = np.unique(np.asarray(sources, dtype=np.int64))
    if len(sources) == 0:
        return np.full(total, np.inf), np.full(total, -1, dtype=np.int64)
    distance, _, found = dijkstra(graph, directed=False, indices=sources, min_only=True, return_predecessors=True)
    edges = graph.tocoo()
    start = np.concatenate([edges.row, edges.col]).astype(np.int64)
    end = np.concatenate([edges.col, edges.row]).astype(np.int64)
    step = np.concatenate([edges.data, edges.data])
    tight = np.isfinite(distance[start]) & (distance[start] + step == distance[end])
    start, end = start[tight], end[tight]
    order = np.argsort(end, kind="stable")
    start, end = start[order], end[order]
    none = np.iinfo(np.int64).max
    found = found.astype(np.int64)
    nearest = np.where(found >= 0, found, none)
    nearest[sources] = sources
    if len(end):
        first = np.flatnonzero(np.r_[True, end[1:] != end[:-1]])
        ends = end[first]
        while True:
            offered = np.minimum.reduceat(nearest[start], first)
            lower = offered < nearest[ends]
            if not lower.any():
                break
            nearest[ends[lower]] = offered[lower]
    nearest[nearest == none] = -1
    return distance, nearest
