# BlurEffect and ColorCorrectionEffect by graphics quality level

Captures of an unmodified Roblox Studio 0.751.0.7511593 (macOS 26.7.3, Apple M4 Pro, Metal, display scale 2) in Edit mode. The place is
`effects-by-quality.rbxlx`: six tiles before a wall in flat light. `EditQualityLevel` was set by script. The files say the level, the
Size and the view in pixels.

- `1608x1238/level*-size*`: BlurEffect alone. `correction-*`: with and without each effect.
- `2234x1238/fixture-level*`: the place as it is (Size 56 and the ColorCorrectionEffect), two takes a level (`--b`).
- `emulated`: the same tiles in Studio's device emulator, drawn at 1580 x 1186 (vga) and 2108 x 1186.
- `model.py`: the blur as a small numpy model, which the reaches below were read with.

Texels to either side, of the reaches 5 to 16 the one with the smallest rms:

| View | Level 1, Size 56 | Level 16, Size 24 | Level 16, Size 56 |
| --- | --- | --- | --- |
| 1580 x 1186 | 7 | 7 to 8 | 15 |
| 1608 x 1238 | 7 | 7 | 15 to 16 |
| 2108 x 1186 | 7 | 7 | 15 |
| 2234 x 1238 | 11 | 11 | 15 |

At level 16 the step from 7 to 11 lies between Sizes 27 and 28 in the 1608 x 1238 view and 23 and 24 in the 2234 x 1238 one, the step
from 11 to 15 between 45 and 46 and between 38 and 39.
