import json
from dataclasses import replace

import numpy as np
import pytest

from planetwright import cli
from planetwright.coasts import _segments, coastlines


def directions(coordinates):
    lon, lat = np.radians(coordinates).T
    return np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))


def test_coast_file(tmp_path, planet, monkeypatch):
    monkeypatch.setattr(cli, "build_planet", lambda *args: planet)
    before = planet.digest()
    assert cli.main(["8", "--coasts", "--out", str(tmp_path), "--width", "64"]) == 0
    data = json.loads((tmp_path/"coasts.geojson").read_text(encoding="utf-8"))
    assert data["type"] == "FeatureCollection" and data["features"]
    assert data == coastlines(planet)
    assert planet.digest() == before

    # Cutting at the map edge must preserve the length of the original faces.
    length = 0.0
    for feature in data["features"]:
        assert feature["type"] == "Feature" and feature["properties"] == {}
        assert feature["geometry"]["type"] == "LineString"
        lon, lat = np.array(feature["geometry"]["coordinates"]).T
        assert len(lon) >= 2 and np.all(np.abs(np.diff(lon)) <= 180)
        assert np.all(np.abs(lon) <= 180) and np.all(np.abs(lat) <= 90)
        if (lon[0], lat[0]) != (lon[-1], lat[-1]):
            assert abs(lon[0]) == abs(lon[-1]) == 180
        points = directions(feature["geometry"]["coordinates"])
        chords = np.linalg.norm(np.diff(points, axis=0), axis=1)
        assert np.all(chords > 0)
        length += 2*np.arcsin(chords/2).sum()
    mesh = planet.mesh
    land = planet.elevation_m > 0
    a, b = mesh.faces.T
    assert length*mesh.radius_m == pytest.approx(mesh.face_length_m[land[a] != land[b]].sum(), rel=1e-12)


def test_island_and_sea_level(planet):
    height = np.full(planet.mesh.cells, planet.sea_level_m)
    assert coastlines(replace(planet, height_m=height))["features"] == []
    height[1] += 1  # a pentagonal cell on the prime meridian
    island, = coastlines(replace(planet, height_m=height))["features"]
    ring = island["geometry"]["coordinates"]
    assert len(ring) == 6 and ring[0] == ring[-1]
    faces = (planet.mesh.faces == 1).any(axis=1)
    corners = planet.mesh.corners[np.unique(planet.mesh.face_corners[faces])]
    assert np.allclose((corners @ directions(ring[:-1]).T).max(axis=1), 1.0)


def test_antimeridian():
    east, west = np.array([-1., 1., 1.]), np.array([-1., -1., 1.])
    edge = np.array([-1., 0., 1.])
    for a, b, side in [(east, west, 180), (west, east, -180)]:
        (start, end), (restart, finish) = _segments(a, b)
        assert end == pytest.approx((side, 45)) and restart == pytest.approx((-side, 45))
        assert list(_segments(a, edge)) == [(start, end)]
        assert list(_segments(edge, b)) == [(restart, finish)]
