# The sky, its light and the moon's disc between sunset and sunrise

Captures of an unmodified Roblox Studio 0.751.0.7511593 (macOS 26.7.3, Apple M4 Pro, Metal, display scale 2) in Edit mode, in a place of
my own that was never published. A script set ClockTime (in the file names, hours and hundredths), EnvironmentDiffuseScale (`scale`),
GeographicLatitude and ExposureCompensation. EditQualityLevel 21, a view of 2234 x 1238 pixels, StarCount 0. Ordinary window captures.

- `sky-tint-by-clock`: the default sky without sun and moon, FieldOfView 100, looking level along -Z; a strip through the middle. The
  tint is the square root of the light at the top and at the bottom over the same at 12:00.
- `moon-disc-black-sky`: the moon over a black skybox, FieldOfView 20, cropped to it and averaged over cells of 16 pixels, since the
  full pictures would come close to a copy of Roblox's own image of the moon.
- `night-light`: a white block on a gray floor. Ambient and OutdoorAmbient 70, Brightness 3, latitude 41.73, ExposureCompensation 1.
  `--b` is a second take, in the opposite order. All 42 repeat to within 1 of 255.
- `night-views`: 12 views of the sky and moon at settings picked before r-object was compared with any of them, and not used for the
  tables.
- `sky.csv`, `light.csv`, `moon.csv`: the colours read from the pictures at full size, as shown (0 to 255). In `sky.csv` the tints are
  worked out from them, and in `moon.csv` the strength; both use r-object's tone curve, undone.

The night-light and night-views pictures and 8 of the 48 of the moon were taken twice and repeat to within 1 of 255. The sky strips were taken
once.
