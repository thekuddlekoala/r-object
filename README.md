# Terrain water

Viewport captures of an unmodified Roblox Studio 0.751.0.7511593 (macOS, Apple M4 Pro, graphics quality level 21, 2234 x 1238 pixels), made with documented scripting APIs and ordinary screen captures. The place is unpublished. The files here are at half size.

- `mix/<n>`: a flat pool without waves seen from above under white `Ambient` and `OutdoorAmbient` alone and a black sky, over white (upper) and black (lower) plates 1 to 22 studs deep. `WaterColor`, `WaterTransparency` and `WaterReflectance` in order: (0.05, 0.33, 0.36) at 0.3, 0, 0.1, 0.5, 0.8 and 1; at 0.3 white, black and red; white at 1 and 0; (0.5, 0.5, 0.5) at 0 and 0.3; all without reflection; then the first again with `WaterReflectance` 1, 0.5 and 0.
- `sun/<time>`: opaque grey (128) water without reflection beside a plate of the same colour, lit by the sun alone at Brightness 2.
- `transparent/studio`: plates of SmoothPlastic and Glass at Transparency 0.5 and of Neon, under the water (front row) and above it (back row).
- `held-out/<n>-studio`: random colours, transparencies, reflectances, suns, ambients and cameras (`settings.json`), taken after the rule was fixed.
- `depth/<n>`: black and white water over the open sky and over floors, which the loss with depth comes from. In order: over the open sky black water at `WaterTransparency` 1, 0.6, 0.3 and 0, white water at the same four; black and white at 0.6 with 4 and 60 studs of water; no water; black and white at 0.6 over a floor 22 studs deep; black at 0.6 over one 60 studs deep.
- `distance/<n>`: the same water seen from 45 to 3000 studs, over depths of 10 to 3000 studs and at tilts of 0 to 70 degrees, which the closing between 250 and 500 studs comes from.
- `recorded/pool`: the pool of the recorded test. Taken three times, equal at its eight points.
