# A MaterialVariant whose ColorMap does not exist

Unmodified Roblox Studio 0.751.0.7511593 in Edit mode (macOS 26.7.3, Apple M4 Pro, Metal, graphics quality level 21, 2230 x 1238 pixels), made with documented scripting APIs and ordinary screen captures in an unpublished place made for this.

Six SmoothPlastic parts of 4 x 4 x 1 studs, Color (200, 60, 30), under white ambient light alone. Four have a MaterialVariant whose ColorMap is an asset id that does not exist, in AlphaMode Opaque, Overlay, Transparency and TintMask. The fifth has a variant without any map, the sixth none.

- `means.csv`: the mean colour of each part's middle, before the variants, about 0.25, 3 and 6 seconds after they are made, without them, and again with new ids.
- `studio-while-loading.png` (0.25 s) and `studio-after.png` (3 s), at half size. From right to left: Opaque, Overlay, Transparency, TintMask, no maps, no variant.

Until Studio has its answer a part shows its whole colour, and at half after that, in every mode alike. In both takes the Opaque one, made first, already had its answer at 0.25 s. No mode ever shows white.
