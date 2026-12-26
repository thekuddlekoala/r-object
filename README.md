# Terrain without the 2022 materials

Viewport captures of an unmodified Roblox Studio 0.751.0.7511593 (macOS 26.7.3, Apple M4 Pro, Metal, graphics quality level 21, 2230 x 1238 pixels), made with documented scripting APIs and ordinary screen captures. The place is unpublished and made for this; its MaterialService does not have the 2022 materials on. Pictures are at half size. Files named `r-object` are r-object's own pictures, `before` those of the commit before this change.

- `balls`: balls of 60 studs (`sandstone-large`: 180) of four materials with pictures of their own for the top, the sides or the bottom, under white ambient light alone. The change from one to the other was read off these and off views from other sides.
- `faces.csv`: 64-stud cubes of all 21 materials from 40 studs before the top, two sides and the bottom: what is left between Studio's mean colour and r-object's.
- `close.csv`: flat Mud, Cobblestone, Grass and Rock from 5 to 80 studs above: means, and r-object's contrast over Studio's in five bands of detail. 10 to 80 studs were used for the fit.
- `held-out`: every third of 24 scenes in random materials, colours, lights and views (`held-out-settings.json`), set aside before anything was fitted. `held-out.csv` has the scores of all.
- `glow`: CrackedLava glows. `no-light` is a block without any light. `means.csv` has the mean colours of CrackedLava and Pavement, each in two colours under six lights; the glow was fitted to CrackedLava without light and under ambient light there. `new-0` to `new-3` are four scenes in random colours, lights and views (`new-settings.json`) taken after the fit.
  `slots.csv` has CrackedLava in eight slot colours without light and under white ambient light, from one view, and `rules.csv` how far two rules are off per pixel (rms, levels of 255, without light): the glow's strength by the map's own texel, or by the texel in the slot's colour. Both were fitted to the default colour and (31, 63, 213) alone, where they agree. In the six darker colours only the first holds. `dark-slot-no-light` is the middle of the block in (58, 39, 18): Studio, r-object, and r-object before this was corrected.
- `tile-sizes.csv`: the tile size of every picture, and what it was measured from. In one column the size at which a picture fits best, good to 1 to 2 %. In the next, for those shifted by whole steps, the size at which the shifts between the grid's corners fall on the steps, which is far sharper. The rest have no such steps; the last column says which of them were set to a size measured the second way.

The CrackedLava rows of `held-out.csv` and `faces.csv` are with the glow. It was looked for because of scene 3 of `held-out`, and fitted at that scene's view, so scene 3 is no longer held out.

All r-object pictures and scores were taken again on 443b1f40, after how blurred the textures are and their colour offset had been fitted again to `close.csv`'s and `faces.csv`'s Studio pictures. The held-out scenes were not used for that. CrackedLava's were taken once more after its glow was corrected (`slots.csv`).

Studio shifts and turns the textures at each corner of the 4-stud grid. Its shifts are the same when the cells are filled again and differ from place to place; r-object's come from a hash of the corner. So the pictures agree in what the terrain looks like, not in where each stone is.
