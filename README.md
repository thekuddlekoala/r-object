# Sun shadow map captures

Studio 0.751.0.7511593 for macOS (Apple GPU, Metal), Edit view of an unpublished local place, graphics quality level 21, sRGB, the 1608 x 1238 pixel viewport at two pixels a point. Each scene was built with the documented scripting API and kept once two successive window captures agreed. The small squares at the bottom left number the scene; leave out the last 14 rows.

`sun-maps/scenes.json` has every scene: camera, ClockTime, ShadowSoftness and its parts (all SmoothPlastic, `c` a gray of 255, `t` Transparency). GeographicLatitude 38, Brightness 2, no ambient or environment light.

`sun-maps/held-out/` has 24 more scenes (2234 x 1238), drawn at random: 26 blocks each, ClockTime 8.5 to 16.4, ShadowSoftness 0 to 0.8, fields of view 20 to 80, the camera 45 to 450 studs away, half of them aslant. No value was fitted to them. An update notice of the Rojo plugin covered the bottom right corner in Studio. In these pictures that corner is painted over in magenta (from x 1530 and y 1000), and it was left out of every score.

`sun-maps/switch/` has 80 views of a field of small plates over a floor, for telling which shadow map each place takes: `sw*` for finding the rule, `hs*` held out (random suns, latitudes, cameras and places up to 900 studs from the origin). A hard sun (ShadowSoftness 0). Plate (i, k), i from -15 to 15 and k from -11 to 11, is `side` x 0.06 `pitch` x 0.8 `side` studs, `height` studs up, at target + `pitch` * (i + 0.13 k, k + 0.17 i) along X and Z. Saved in gray, with the corner under the same notice painted over. `sun-map-switch.png` shows three of them.

`far-sun-shadows-2.png`: Studio, main at 00338a0c and the change, for `check-d150-n4-s0` and `soft-c4-f20-s1`.

# Voxel light grid captures

`voxel-sun/` has the floor 670 studs from the camera, past the shadow maps' reach, beside and under a 60-stud plate, taken the same way. `voxel-sun/scenes.json` has the scenes. Every `vox-*` view waited nine seconds for the light grid to settle and was taken twice, the second time (`--b`) in reverse order. `far-*` are single takes.

`voxel-sun-before-after.png`: Studio, r-object before and r-object after, for the noon, 9:30 and 16:12 suns.
