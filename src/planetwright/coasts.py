"""The faces between land and sea, joined into lines at the mesh's corners."""
from __future__ import annotations

import math
from collections import defaultdict


def _lon_lat(point):
    x, y, z = point
    return math.degrees(math.atan2(y, x)), math.degrees(math.atan2(z, math.hypot(x, y)))


def _segments(a, b):
    """Cut a face at the antimeridian, keeping a corner on the cut on the same side as its neighbour."""
    start, end = _lon_lat(a), _lon_lat(b)
    if abs(start[0] - end[0]) <= 180:
        yield start, end
    elif abs(start[0]) == 180:
        yield (-start[0], start[1]), end
    elif abs(end[0]) == 180:
        yield start, (-end[0], end[1])
    else:
        # The chord meets y = 0 in the same direction as the great-circle crossing.
        x, _, z = abs(b[1])*a + abs(a[1])*b
        latitude = math.degrees(math.atan2(z, -x))
        side = math.copysign(180, start[0])
        yield start, (side, latitude)
        yield (-side, latitude), end


def coastlines(planet) -> dict:
    """A GeoJSON FeatureCollection of lines along the coasts, in degrees east and north."""
    mesh = planet.mesh
    land = planet.elevation_m > 0
    a, b = mesh.faces.T
    neighbours = defaultdict(list)
    for i, j in mesh.face_corners[land[a] != land[b]]:
        for start, end in _segments(mesh.corners[i], mesh.corners[j]):
            neighbours[start].append(end)
            neighbours[end].append(start)

    # Three cells meet at each corner, so a coast entering it has exactly one way out.
    # Start with the ends at the cut. All that remains afterwards is closed loops.
    ends = [point for point, near in neighbours.items() if len(near) == 1]
    features = []
    for start in ends + list(neighbours):
        if start not in neighbours:
            continue
        line = [start]
        while line[-1] in neighbours:
            near = neighbours.pop(line[-1])
            if len(line) > 1:
                near.remove(line[-2])
            if not near:
                break
            line.append(near[0])
        geometry = {"type": "LineString", "coordinates": [list(point) for point in line]}
        features.append({"type": "Feature", "properties": {}, "geometry": geometry})
    return {"type": "FeatureCollection", "features": features}
