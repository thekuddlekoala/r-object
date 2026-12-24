# Sun shadow map captures

Studio 0.751.0.7511593 for macOS (Apple GPU, Metal), Edit view of an unpublished local place, graphics quality level 21, sRGB, the 1608 x 1238 pixel viewport at two pixels a point. Each scene was built with the documented scripting API and kept once two successive window captures agreed. The small squares at the bottom left number the scene; leave out the last 14 rows.

`sun-maps/scenes.json` has every scene: camera, ClockTime, ShadowSoftness and its parts (all SmoothPlastic, `c` a gray of 255, `t` Transparency). GeographicLatitude 38, Brightness 2, no ambient or environment light.

# Voxel light grid captures

`voxel-sun/` has the floor 670 studs from the camera, past the shadow maps' reach, beside and under a 60-stud plate, taken the same way. `voxel-sun/scenes.json` has the scenes. Every `vox-*` view waited nine seconds for the light grid to settle and was taken twice, the second time (`--b`) in reverse order. `far-*` are single takes.

`voxel-sun-before-after.png`: Studio, r-object before and r-object after, for the noon, 9:30 and 16:12 suns.
