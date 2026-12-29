from types import SimpleNamespace

import numpy as np

from planetwright import render


def test_plate_edges_wrap_and_use_the_face_kind():
    lon = np.radians([179, -179, -60, -45, 45, 60])
    corners = np.column_stack([np.cos(lon), np.sin(lon), np.zeros_like(lon)])
    mesh = SimpleNamespace(corners=corners, face_corners=np.arange(6).reshape(3, 2),
                           points=np.eye(3), radius_m=1.0)
    planet = SimpleNamespace(mesh=mesh, elevation_m=np.zeros(3),
                             boundary_face=np.array([2, 0, 1]), boundary_kind=np.array([1, -1, 0]))
    image = render.plate_map(planet, 360)
    assert tuple(image[90, 0]) == tuple(image[90, -1]) == (220, 30, 50)
    assert tuple(image[90, 125]) == (255, 215, 0)
    assert tuple(image[90, 230]) == (0, 230, 230)
    assert tuple(image[90, 180]) == (98, 138, 84)
