# Terrain water

Viewport captures of an unmodified Roblox Studio 0.751.0.7511593 (macOS, Apple M4 Pro, graphics quality level 21, 2234 x 1238 pixels), made with documented scripting APIs and ordinary screen captures. The place is unpublished. The files here are at half size.

- `mix/<n>`: a flat pool without waves seen from above under white `Ambient` and `OutdoorAmbient` alone and a black sky, over white (upper) and black (lower) plates 1 to 22 studs deep. `WaterColor`, `WaterTransparency` and `WaterReflectance` in order: (0.05, 0.33, 0.36) at 0.3, 0, 0.1, 0.5, 0.8 and 1; at 0.3 white, black and red; white at 1 and 0; (0.5, 0.5, 0.5) at 0 and 0.3; all without reflection; then the first again with `WaterReflectance` 1, 0.5 and 0.
- `sun/<time>`: opaque grey (128) water without reflection beside a plate of the same colour, lit by the sun alone at Brightness 2.
- `transparent/studio`: plates of SmoothPlastic and Glass at Transparency 0.5 and of Neon, under the water (front row) and above it (back row).
- `held-out/<n>-studio`: random colours, transparencies, reflectances, suns, ambients and cameras (`settings.json`), taken after the rule was fixed.
- `depth/<n>`: black and white water over the open sky and over floors, which the loss with depth comes from. In order: over the open sky black water at `WaterTransparency` 1, 0.6, 0.3 and 0, white water at the same four; black and white at 0.6 with 4 and 60 studs of water; no water; black and white at 0.6 over a floor 22 studs deep; black at 0.6 over one 60 studs deep.
- `distance/<n>`: the same water seen from 45 to 3000 studs, over depths of 10 to 3000 studs and at tilts of 0 to 70 degrees, which the closing between 250 and 500 studs comes from.
- `recorded/pool`: the pool of the recorded test. Taken three times, equal at its eight points.
- `combinations/<scene>-studio`, `-before`, `-after`: the pool with other things, in Studio, in r-object at 91d05d7b and with the change. `attach`: a Decal, a Texture, a SurfaceGui and a BillboardGui under water (front) and above it (back); r-object's pictures show neither GUI, before or after. `effects`: a Beam, a ForceField part, a Highlight and a SelectionBox, the same way. `glass`: two Glass panes and one of SmoothPlastic at Transparency 0.5 in front of the water. `lamps`: a PointLight, SpotLight and SurfaceLight over it at night. `shadow`, `shadow-far`: shadows on clear and on opaque water. `below-up`, `below-flat`: the camera under water. `fog`: FogStart 60, FogEnd 200. `low1`, `low10`, `low18`: graphics quality levels 1, 10 and 18. `old-*`: without the 2022 materials. `soft`: LightingStyle Soft, also without them.

Average difference from Studio over the whole picture (levels of 255) and pixels within 5 in every channel. Studio's ripples are in the captures and not in r-object:

| scene | before | within 5 | after | within 5 |
|---|---|---|---|---|
| attach | 10.9 | 48 % | 6.1 | 70 % |
| effects | 11.5 | 48 % | 5.4 | 71 % |
| glass | 7.8 | 61 % | 4.9 | 74 % |
| lamps | 13.5 | 76 % | 4.3 | 84 % |
| shadow | 11.2 | 57 % | 3.9 | 84 % |
| shadow-far | 13.1 | 32 % | 6.0 | 70 % |
| below-up | 64.3 | 3 % | 64.3 | 3 % |
| below-flat | 41.6 | 21 % | 41.6 | 21 % |
| fog | 8.5 | 52 % | 3.7 | 84 % |
| low1 | 30.1 | 38 % | 23.0 | 38 % |
| low10 | 28.9 | 37 % | 22.3 | 37 % |
| low18 | 9.6 | 53 % | 5.1 | 72 % |
| old-attach | 10.1 | 44 % | 6.9 | 55 % |
| old-glass | 7.6 | 50 % | 5.7 | 56 % |
| old-shadow | 11.7 | 54 % | 4.3 | 77 % |
| soft | 9.4 | 44 % | 6.1 | 55 % |
