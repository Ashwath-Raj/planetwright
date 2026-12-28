"""The mesh: cells of nearly equal size covering a sphere, without poles or seams.

A 20-sided solid is refined by halving its edges `level` times. Every point becomes a cell with six neighbours,
except twelve cells which have five. Level 6 has 40,962 cells about 120 km apart; each level more has four times
as many cells, half as far apart.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Mesh:
    """The cells of a sphere and the faces between them. Points and corners are unit vectors."""

    level: int
    radius_m: float
    points: np.ndarray         # (cells, 3): each cell's centre
    corners: np.ndarray        # (corners, 3): the points where three cells meet
    area_m2: np.ndarray        # (cells,)
    faces: np.ndarray          # (faces, 2): the two neighbouring cells, lower number first
    face_corners: np.ndarray   # (faces, 2): the two corners at the ends of the face
    distance_m: np.ndarray     # (faces,): between the two cells' centres
    face_length_m: np.ndarray  # (faces,)

    @property
    def cells(self) -> int:
        return len(self.points)

    def scaled(self, radius_m: float) -> "Mesh":
        """The same mesh on a sphere of another radius; the mesh must be of unit radius."""
        if self.radius_m != 1.0:
            raise ValueError("only a mesh of unit radius can be scaled")
        radius = float(radius_m)
        if not (math.isfinite(radius) and radius > 0.0):
            raise ValueError("the radius must be a positive number of metres")
        return replace(self, radius_m=radius, area_m2=self.area_m2*radius**2, distance_m=self.distance_m*radius,
                       face_length_m=self.face_length_m*radius)


def _icosahedron():
    ring = math.atan(0.5)
    points = [(0.0, 0.0, 1.0)]
    for offset, latitude in ((0.0, ring), (36.0, -ring)):
        for step in range(5):
            longitude = math.radians(offset + 72.0*step)
            points.append((math.cos(latitude)*math.cos(longitude), math.cos(latitude)*math.sin(longitude), math.sin(latitude)))
    points.append((0.0, 0.0, -1.0))
    triangles = []
    for step in range(5):
        after = (step + 1) % 5
        triangles += [(0, 1 + step, 1 + after), (1 + step, 6 + step, 1 + after),
                      (6 + step, 6 + after, 1 + after), (11, 6 + after, 6 + step)]
    return np.array(points, dtype=np.float64), np.array(triangles, dtype=np.int64)


def _edges(triangles):
    """Every triangle's three edges, first all a-b, then all b-c, then all c-a, lower number first."""
    a, b, c = triangles.T
    low = np.concatenate([np.minimum(a, b), np.minimum(b, c), np.minimum(c, a)])
    high = np.concatenate([np.maximum(a, b), np.maximum(b, c), np.maximum(c, a)])
    return low, high


def _unit(vectors):
    return vectors/np.linalg.norm(vectors, axis=1)[:, None]


def _refine(points, triangles):
    """Split every triangle into four at the middles of its edges."""
    count = len(points)
    low, high = _edges(triangles)
    pairs, where = np.unique(low*count + high, return_inverse=True)
    middle = _unit(points[pairs // count] + points[pairs % count])
    a, b, c = triangles.T
    ab, bc, ca = (count + where).reshape(3, len(triangles))
    finer = np.concatenate([np.stack(corner, axis=1) for corner in ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))])
    return np.concatenate([points, middle]), finer


def _arc(first, second):
    return np.arctan2(np.linalg.norm(np.cross(first, second), axis=1), np.einsum("ij,ij->i", first, second))


def _triangle_area(first, second, third):
    """The areas of spherical triangles on the unit sphere."""
    triple = np.abs(np.einsum("ij,ij->i", first, np.cross(second, third)))
    return 2.0*np.arctan2(triple, 1.0 + np.einsum("ij,ij->i", first, second) + np.einsum("ij,ij->i", second, third)
                          + np.einsum("ij,ij->i", third, first))


def unit_mesh(level: int) -> Mesh:
    """The mesh at a level of refinement, on a sphere of radius one."""
    if isinstance(level, bool) or not isinstance(level, int) or level < 0:
        raise ValueError("the level must be a whole number, zero or more")
    points, triangles = _icosahedron()
    for _ in range(level):
        points, triangles = _refine(points, triangles)
    cells = len(points)
    a, b, c = (points[triangles[:, i]] for i in range(3))
    corners = _unit(np.cross(b - a, c - a))

    # Each cell takes, from every triangle it is a corner of, the part of that triangle nearest to it.
    area = np.zeros(cells)
    mid_ab, mid_bc, mid_ca = _unit(a + b), _unit(b + c), _unit(c + a)
    for column, own, before, after in ((0, a, mid_ca, mid_ab), (1, b, mid_ab, mid_bc), (2, c, mid_bc, mid_ca)):
        np.add.at(area, triangles[:, column], _triangle_area(own, before, corners) + _triangle_area(own, corners, after))

    # A face is an edge shared by two triangles; their centres are the face's two ends.
    low, high = _edges(triangles)
    keys = low*cells + high
    order = np.argsort(keys, kind="stable")
    owner = np.tile(np.arange(len(triangles), dtype=np.int64), 3)[order]
    pairs = keys[order][0::2]
    faces = np.stack([pairs // cells, pairs % cells], axis=1)
    face_corners = np.stack([owner[0::2], owner[1::2]], axis=1)
    return Mesh(level=level, radius_m=1.0, points=points, corners=corners, area_m2=area, faces=faces, face_corners=face_corners,
                distance_m=_arc(points[faces[:, 0]], points[faces[:, 1]]),
                face_length_m=_arc(corners[face_corners[:, 0]], corners[face_corners[:, 1]]))
