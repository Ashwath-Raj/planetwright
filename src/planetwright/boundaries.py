"""Step 2: what happens where plates meet. Each boundary face opens, closes or slides, by its two plates' motions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sphere import CONVERGENT, DIVERGENT, TRANSFORM, Refused, unit


@dataclass(frozen=True)
class Boundary:
    """The faces between plates, and for each: its kind, its opening (negative where it closes) and its sliding, in m a year."""

    face: np.ndarray
    kind: np.ndarray
    opening: np.ndarray
    sliding: np.ndarray
    closing_rate: np.ndarray   # the opening across the boundary's real direction, which sets how high mountains rise


def find_boundary(mesh, plate, omega, motions):
    """The boundary of a set of plates. A mesh's boundary is a zigzag, and one face's direction says little about the
    boundary's, so rates are read over steps of several faces."""
    faces = mesh.faces
    face = np.flatnonzero(plate[faces[:, 0]] != plate[faces[:, 1]])
    a, b = faces[face, 0], faces[face, 1]
    middle = unit(mesh.points[a] + mesh.points[b])
    across = mesh.points[b] - mesh.points[a]
    across = unit(across - (across*middle).sum(axis=1, keepdims=True)*middle)
    velocity = np.cross(omega[plate[b]], middle*mesh.radius_m) - np.cross(omega[plate[a]], middle*mesh.radius_m)
    own = (velocity*across).sum(axis=1)
    speed = np.hypot(own, np.linalg.norm(velocity - own[:, None]*across, axis=1))

    length = mesh.face_length_m[face]
    steps = _steps(mesh, plate, face, _faces_in_a_step(motions, mesh.level))
    opening = own.copy()
    for step in steps:
        opening[step] = (length[step]*own[step]).sum()/length[step].sum()
    sliding = np.sqrt(np.maximum(speed*speed - opening*opening, 0.0))

    chords = _chords(mesh, plate, face)
    closing = opening.copy()
    for step in steps:
        chord = mesh.radius_m*float(np.linalg.norm(chords[step].sum(axis=0)))
        if chord > 0.0:
            closing[step] = float((length[step]*opening[step]).sum())/chord

    threshold = float(motions["threshold_m_per_yr"])
    kind = np.where(opening > threshold, DIVERGENT, np.where(opening < -threshold, CONVERGENT, TRANSFORM)).astype(np.int8)
    return Boundary(face=face, kind=kind, opening=opening, sliding=sliding, closing_rate=closing)


def _faces_in_a_step(motions, level):
    """A step keeps its length on the ground, so it has twice the faces at each finer level."""
    count = motions["step_faces_at_level_6"]*2.0**(level - 6)
    if count < 1.0 or count != int(count):
        raise ValueError("level %d is too coarse to read the plates' boundaries; use level 3 or more" % level)
    return int(count)


def _steps(mesh, plate, face, size):
    """The boundary's faces in order along it, cut into steps of `size` faces."""
    corners = mesh.face_corners[face]
    out = []
    for members, ends in _pieces(mesh, plate, face):
        order = _walk(members, ends, corners)
        out += [np.array(order[i:i + size]) for i in range(0, len(order), size)]
    return out


def _pieces(mesh, plate, face):
    """The boundary's connected pieces, each between one pair of plates: its faces and its two ends (none for a loop)."""
    pairs = np.sort(plate[mesh.faces[face]], axis=1).tolist()
    corners = mesh.face_corners[face].tolist()
    parent = list(range(len(face)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen, touching = {}, {}
    for i, (lower, higher) in enumerate(pairs):
        for corner in corners[i]:
            key = (lower, higher, corner)
            touching[key] = touching.get(key, 0) + 1
            if key in seen:
                a, b = root(i), root(seen[key])
                if a != b:
                    parent[a] = b
            else:
                seen[key] = i
    groups = {}
    for i in range(len(face)):
        groups.setdefault(root(i), []).append(i)
    out = []
    for members in groups.values():
        ends = sorted({c for i in members for c in corners[i] if touching[(*pairs[i], c)] == 1})
        if len(ends) not in (0, 2):
            raise Refused("a plate boundary is neither a line nor a loop")
        out.append((members, ends))
    return out


def _walk(members, ends, corners):
    """A piece's faces in order, from one end to the other or once round."""
    at = {}
    for f in members:
        for corner in corners[f]:
            at.setdefault(int(corner), []).append(f)
    if ends:
        start = at[ends[0]][0]
        corner = next(int(c) for c in corners[start] if int(c) != ends[0])
    else:
        start = members[0]
        corner = int(corners[start][1])
    order = [start]
    while len(order) < len(members):
        order.append(next(f for f in at[corner] if f != order[-1]))
        corner = next(int(c) for c in corners[order[-1]] if int(c) != corner)
    return order


def _chords(mesh, plate, face):
    """Each face as a vector between its corners, all pointing the same way along the boundary."""
    cells = mesh.faces[face]
    first, second = mesh.corners[mesh.face_corners[face, 0]], mesh.corners[mesh.face_corners[face, 1]]
    lower_first = (plate[cells[:, 0]] < plate[cells[:, 1]])[:, None]
    points = mesh.points
    a = np.where(lower_first, points[cells[:, 0]], points[cells[:, 1]])
    b = np.where(lower_first, points[cells[:, 1]], points[cells[:, 0]])
    middle = first + second
    middle = middle/np.linalg.norm(middle, axis=1, keepdims=True)
    sign = np.sign((np.cross(second - first, middle)*(b - a)).sum(axis=1))
    return sign[:, None]*(second - first)
