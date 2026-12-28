import json
import struct
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from planetwright import render
from planetwright.cli import main


def read_png(path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    at, body = 8, b""
    while at < len(data):
        size, name = struct.unpack(">I4s", data[at:at + 8])
        part = data[at + 8:at + 8 + size]
        assert struct.unpack(">I", data[at + 8 + size:at + 12 + size])[0] == zlib.crc32(name + part)
        if name == b"IHDR":
            width, height, bits, colour = struct.unpack(">IIBB", part[:10])
        if name == b"IDAT":
            body += part
        at += 12 + size
    rows = np.frombuffer(zlib.decompress(body), dtype=np.uint8).reshape(height, -1)[:, 1:]
    return rows.reshape(height, width, 3) if colour == 2 else rows.copy().view(">u2")


def test_png_round_trip(tmp_path):
    colour = np.arange(5*7*3, dtype=np.uint8).reshape(5, 7, 3)
    grey = np.arange(35, dtype=np.uint16).reshape(5, 7)*1000
    for name, pixels in (("colour.png", colour), ("grey.png", grey)):
        render.write_png(tmp_path/name, pixels)
        assert np.array_equal(read_png(tmp_path/name), pixels)
    with pytest.raises(ValueError):
        render.write_png(tmp_path/"bad.png", colour.astype(float))


def test_height_map_spans_the_planet(planet):
    grey, low, high = render.height_map(planet, 256)
    assert grey.shape == (128, 256) and grey.min() == 0 and grey.max() == 65535
    assert planet.elevation_m.min() <= low < 0.0 < high <= planet.elevation_m.max()


def test_globe_has_a_white_surround(planet):
    globe = render.picture(planet, render.globe_directions(64))
    assert (globe[0, 0] == 255).all() and not (globe[32, 32] == 255).all()


def test_seafloor_age_map_masks_land_and_ignores_nan_neighbours():
    planet = SimpleNamespace(
        mesh=SimpleNamespace(points=np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])),
        age_myr=np.array([0., 100., np.nan]),
    )
    directions = np.array([[[1., 0., 0.], [0.8, 0.6, 0.], [0., 1., 0.], [0., 0., 1.]]])
    pixels, max_age = render.seafloor_age_picture(planet, directions)
    assert max_age == 100
    assert pixels.dtype == np.uint8 and pixels.shape == (1, 4, 3)
    assert tuple(pixels[0, 0]) == (220, 60, 40)
    assert tuple(pixels[0, 2]) == (30, 80, 180)
    assert tuple(pixels[0, 3]) == (220, 220, 220)
    assert not np.array_equal(pixels[0, 1], pixels[0, 3])
    assert 30 < pixels[0, 1, 0] < 220  # finite blend beside the non-seafloor cell


def test_seafloor_age_map_no_finite_ages():
    planet = SimpleNamespace(
        mesh=SimpleNamespace(points=np.eye(3)), age_myr=np.full(3, np.nan),
    )
    pixels, max_age = render.seafloor_age_picture(planet, np.eye(3)[None, ...])
    assert max_age == 0
    assert (pixels == 220).all()


def test_command(tmp_path, capsys):
    (tmp_path/"s.json").write_text('{"continents": {"share": 0.3}}')
    out = tmp_path/"planet"
    assert main(["8", "--level", "4", "--out", str(out), "--width", "200", "--settings", str(tmp_path/"s.json")]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["globe.png", "height.png", "map.png", "planet.npz", "seafloor-age.png", "summary.json"]
    summary = json.loads((out/"summary.json").read_text())
    age_pixels = read_png(out/"seafloor-age.png")
    assert age_pixels.shape == (100, 200, 3)
    assert summary["seafloor_age_map"]["oldest_myr"] > 0
    assert (age_pixels == 220).all(axis=-1).any()
    assert (~(age_pixels == 220).all(axis=-1)).any()
    with np.load(out/"planet.npz") as saved:
        assert saved["elevation_m"].max() == summary["highest_m"] and int(saved["seed"]) == 8
        assert json.loads(str(saved["settings"]))["continents"]["share"] == 0.3
    assert "Land covers" in capsys.readouterr().out


def test_command_explains_what_went_wrong(tmp_path, capsys):
    (tmp_path/"dry.json").write_text('{"planet": {"ocean_volume_m3": 1e16}}')
    (tmp_path/"slip.json").write_text('{"planets": {}}')
    common = ["8", "--level", "4", "--out", str(tmp_path/"p"), "--settings"]
    assert main(common + [str(tmp_path/"dry.json")]) == 1 and "Try another seed" in capsys.readouterr().err
    assert main(common + [str(tmp_path/"slip.json")]) == 2 and "unknown setting" in capsys.readouterr().err
    assert main(common + [str(tmp_path/"none.json")]) == 2
    assert not (tmp_path/"p").exists()
