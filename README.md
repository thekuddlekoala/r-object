# Terrain colours without the 2022 materials

Viewport captures of an unmodified Roblox Studio 0.751.0.7511593 (macOS, Apple M4 Pro, graphics quality level 21, 2234 x 1238 pixels), made with documented scripting APIs and ordinary screen captures. The place is unpublished and has `MaterialService.Use2022Materials` off. `held-out` is at half size. The pictures of `older-materials` and `older-grass` are averaged over cells of 32 x 32 pixels, since Roblox doesn't publish those textures; that keeps the mean colours the table comes from.

- `older-materials/<material>-<colour>`: flat terrain of each default material seen from above under white `Ambient` and `OutdoorAmbient` alone, its `SetMaterialColor` the default, white, (128, 0, 0) and (0, 128, 0). In the Brick and WoodPlanks pictures the left half is a part lying on the terrain; in others it is hidden under the terrain. The means of the table in `old_materials.rs` come from the default colour's pictures.
- `older-grass/<colour>`: the same with 16 colours on Grass, which the rule was found on.
- `plates.png`: SmoothPlastic plates of grey 0 to 255 in steps of 5 in the same light, which turn a shown level into a colour.
- `held-out/<n>-studio`: six materials in random colours (`colours.json`) under a default sky and sun, taken after the rule was fixed.
- `recorded/terrain-tints`: the twelve materials of the recorded test, averaged over cells of 16 x 16 pixels. The test's levels are the means of 160 x 160 pixels of the full picture. Taken three times, filled in different orders, with the same means (Sand twice, since the first take had another colour).
