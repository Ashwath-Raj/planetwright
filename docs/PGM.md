# Open a height map in GIMP

For a planet you have already built, save the same 16-bit samples as a
binary PGM file. Open the file directly in GIMP.

```python
from planetwright.render import height_map, write_pgm

pixels, low, high = height_map(planet, width=1024)
write_pgm("height.pgm", pixels)
print("Black and white in metres:", low, high)
```

Keep the two heights with the file. The PGM stores grey values only.
A sample of value v represents `low + (high - low) * v / 65535` metres.
