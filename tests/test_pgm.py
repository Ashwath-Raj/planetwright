import numpy as np
import pytest

from planetwright.render import write_pgm


def test_pgm_preserves_height_samples(tmp_path):
    path = tmp_path / "height.pgm"
    pixels = np.array([[0, 1, 256], [65535, 32768, 42]], dtype=np.uint16)
    write_pgm(path, pixels)
    magic, size, maximum, data = path.read_bytes().split(b"\n", 3)
    assert (magic, size, maximum) == (b"P5", b"3 2", b"65535")
    np.testing.assert_array_equal(np.frombuffer(data, dtype=">u2"), pixels.ravel())


@pytest.mark.parametrize("pixels", [np.zeros((2, 2), np.uint8), np.zeros((2, 2, 3), np.uint16)])
def test_pgm_rejects_other_formats(tmp_path, pixels):
    with pytest.raises(ValueError, match="16-bit grey"):
        write_pgm(tmp_path / "height.pgm", pixels)
