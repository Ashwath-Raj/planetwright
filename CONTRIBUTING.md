# Taking part

Questions, bug reports and planets that look wrong are all welcome. For a wrong-looking planet, please give the seed,
the level, any settings you changed and the output of `python -m pip list`.

## Set up

```
python -m pip install -e ".[exact,test]"
python -m pytest
```

The tests take about a minute. `python -m pytest --all-seeds` also checks all 20 reference planets and takes about
three minutes.

## Rules for changes

- **A change that moves planets must say so.** Any change to the order of random draws, or to arithmetic, can change
  every planet. The tests in `tests/test_reference.py` will show it. Such a change needs a reason and a new version
  number, and it makes the reference file again.
- **Every new number needs a source** in [docs/SCIENCE.md](docs/SCIENCE.md), or an honest "chosen" or "tuned".
- Refuse a planet that breaks a rule rather than patching it.

## Good first jobs

1. Add a map projection with less stretching at the poles.
2. Draw plate edges on the map, coloured by closing, sliding and opening.
3. Add a picture of the sea floor's age.
4. Let `planetwright` build a range of seeds in one command.
5. Write the height map in the format of a program you use, such as a game engine.
6. Add a page that turns the globe in a web browser.
7. Test the settings against each other, and give a clearer message for combinations that cannot work.
8. Draw the outline of coasts from the mesh, as GeoJSON.
9. Measure where the time goes, and make level 8 quicker without changing a planet.

Bigger ones: break the ties between plate edges in a fixed way, so that a seed no longer depends on SciPy's version;
erosion and rivers; climate.
