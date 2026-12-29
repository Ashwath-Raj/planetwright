import numpy as np

from planetwright import render


def test_sinusoidal_directions():
    directions = render.sinusoidal_directions(90)
    seen = np.isfinite(directions[..., 0])
    assert directions.shape == (45, 90, 3)
    np.testing.assert_allclose(np.linalg.norm(directions[seen], axis=1), 1.0)
    np.testing.assert_allclose(directions[22], render.map_directions(90)[22])
    # At 60 degrees north the parallel spans half the width.
    assert abs(seen[7].sum() - 45) <= 1
    assert np.isnan(directions[~seen]).all()
    np.testing.assert_allclose(directions[7, 45, 2], np.sin(np.radians(60)))


def test_sinusoidal_picture():
    from types import SimpleNamespace

    mesh = SimpleNamespace(points=np.vstack([np.eye(3), -np.eye(3)]), radius_m=1e6)
    planet = SimpleNamespace(mesh=mesh, elevation_m=np.linspace(-500, 500, 6))
    directions = render.sinusoidal_directions(128)
    image = render.picture(planet, directions)
    assert (image[np.isnan(directions[..., 0])] == 255).all()
    assert (image[32] < 255).any()
