# Ripples and waves of Terrain water

Viewport captures of an unmodified Roblox Studio 0.751.0.7511593 (macOS, Apple M4 Pro, graphics quality level 21, 2234 x 1238 pixels), made with documented scripting APIs and ordinary screen captures. The place is unpublished and made for this. Pictures are at half size; the `-detail` and `timed/ripples` ones are cut-outs of 600 x 400 pixels at full size. Files named `r-object` are r-object's own pictures.

**How the moving water was timed.** With `WaterWaveSpeed` 0 Studio's water stands still, and every still scene here was taken so. Speeds were measured from bursts: a script in the place set each speed at a set clock time, and the time before and after every picture was written down (`*-times.json`, in seconds from the first speed).

- `timed/ripples-<n>`: clear water over a floor whose colour says how far along Z it is, 10 studs down, seen from 150 studs above. `WaterWaveSpeed` 0, 10, 100, 1 and 0, 12 seconds each. Every fourth of 83 pictures is here, the times are of all.
- `timed/waves-<n>`: a strip of black water 8 studs wide along X, 20 studs from Z = 0, seen from its side. (`WaterWaveSize`, `WaterWaveSpeed`) of (1, 10), (0.5, 10), (0.75, 10), (1, 100), (1, 1) and (0.5, 0), 9 seconds each.
- `waves/<n>`: the outline of such strips at `WaterWaveSize` 0, 0.05, 0.15, 0.3, 0.5, 0.75 and 1 standing still: along X at Z = 0 (00 to 06) and at Z = 20 (07 to 13), then along Z at X = 0 and X = 20.
- `size/<n>`: the reflection of a sky white above and black around, at `WaterWaveSize` 0, 1 and 0.5, and with a part over the water.
- `light/00`: a floor like that of `timed/ripples`, coloured along X, standing still. `01` and `02`: the same water under a white sky, clear and then opaque with `WaterReflectance` 1.
- `light/05` to `08`: black water with `WaterReflectance` 1 under a sky white above and black around, from 45, 40, 50 and 45 degrees up.
- `light/09` to `14`: black water (`11`: grey) in the sun alone, at Brightness 3 and 9:00, under a black sky, from four views. `09` and `11` have `WaterReflectance` 0, the others 1.
- `levels/sea-on-<n>` and `sea-off-<n>`: black water in the sun alone at Brightness 1 and 16:00, at graphics quality levels 1 to 21, with `PrioritizeLightingQuality` true (`on`) and false (`off`). The glints fade linearly with the view depth, to none at a depth that grows with the level.
- `levels/pool-<n>`: a pool with pillars at levels 1, 7, 10, 14, 15, 16, 18 and 21. What is behind the ripples bends from 16, where the water also turns from nearly closed to clear.
- `pool`: the pool of the recorded test in Studio, in r-object, and in r-object before the ripples.
- `held-out/<n>`: a third of the 24 pools in random colours, lights and views (`settings.json`) that the scores are of.

Studio's ripples are fixed by the place: a pool cleared and filled again gives the same picture, pixel for pixel, and one 512 studs away another. r-object can't know how Studio draws each corner's place in the pattern and uses its own, so the two agree in how much the water ripples, not in where.
