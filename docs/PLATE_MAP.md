# See how the plates meet

With a finished planet, write an extra map from Python.

```python
from planetwright import render

render.write_png("plates.png", render.plate_map(planet, 2048))
```

Red marks closing edges, gold marks sliding edges and cyan marks opening
edges. The overlay joins each pair of projected face corners with a straight
line. It wraps at the date line. Like the terrain beneath it, it stretches
towards the poles.
