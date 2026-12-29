# A sinusoidal world map

To give each parallel its true length relative to the equator, use the
sinusoidal projection. It preserves area and bends the meridians. The map
keeps the usual width and latitude spacing, so the existing shading uses
the same ground distance per pixel at the centre.

```python
from planetwright import render

directions = render.sinusoidal_directions(1024)
render.write_png("sinusoidal.png", render.picture(planet, directions))
```

Use a planet you have already built. The white corners lie outside the map.
