# The sun's highlight on built-in materials

Studio 0.751.0.7511593 for macOS (Apple M4 Pro, Metal), Edit view of an unpublished local place with the 2022 materials, graphics quality level 21, sRGB, the 1608 x 1238 pixel viewport at two pixels a point. `captures/` has one picture per scene, kept once two successive window captures agreed. The small squares at the bottom left number the scene: leave out the last 14 rows. `scenes.json` has every scene's parts, camera and Lighting. Studio places most materials' textures anew for each part, so pixels can't be compared one by one.

`before-after.png`: Studio, r-object 0.34.0, and r-object with the change. The rows are Metal, Granite, CeramicTiles and gray Metal.

RMS error over the ball (inside 93 % of its radius), green channel of 255, after a Gaussian blur of 8 pixels on both pictures. "Peak" is Studio's brightest level there. The `-lamp` scenes have a PointLight and no sun.

| Scene | Peak | 0.34.0 | With the change |
| --- | --- | --- | --- |
| Metal | 248.4 | 5.45 | 1.47 |
| Foil | 152.2 | 11.38 | 11.93 |
| DiamondPlate | 174.0 | 12.15 | 11.75 |
| CorrodedMetal | 114.1 | 10.65 | 10.52 |
| SmoothPlastic | 143.1 | 0.18 | 0.18 |
| Plastic | 61.0 | 1.19 | 1.19 |
| Glass | 252.4 | 1.91 | 1.91 |
| Ice | 193.9 | 9.31 | 8.85 |
| Marble | 129.3 | 7.34 | 6.45 |
| Granite | 252.4 | 6.50 | 3.27 |
| Slate | 81.9 | 4.91 | 4.94 |
| Concrete | 51.2 | 3.59 | 3.87 |
| Brick | 127.8 | 2.26 | 2.18 |
| Cobblestone | 50.8 | 6.50 | 6.53 |
| Pebble | 98.9 | 13.46 | 13.48 |
| Wood | 58.0 | 2.29 | 2.20 |
| WoodPlanks | 79.6 | 2.17 | 1.27 |
| Fabric | 30.0 | 3.74 | 3.92 |
| Grass | 48.5 | 6.26 | 6.35 |
| Sand | 56.6 | 3.86 | 4.05 |
| Asphalt | 47.0 | 4.08 | 4.11 |
| Basalt | 49.1 | 6.02 | 6.07 |
| CrackedLava | 64.8 | 10.58 | 10.35 |
| Glacier | 116.8 | 12.57 | 12.57 |
| Ground | 40.1 | 5.13 | 5.21 |
| LeafyGrass | 80.9 | 10.46 | 10.49 |
| Limestone | 53.3 | 6.57 | 6.08 |
| Mud | 89.6 | 8.22 | 7.95 |
| Pavement | 61.6 | 8.51 | 8.60 |
| Rock | 52.2 | 6.56 | 6.30 |
| Salt | 46.4 | 3.86 | 3.72 |
| Sandstone | 49.0 | 4.35 | 4.55 |
| Snow | 91.6 | 5.66 | 5.27 |
| Cardboard | 50.6 | 1.06 | 1.42 |
| Carpet | 44.7 | 2.47 | 2.59 |
| CeramicTiles | 247.6 | 4.07 | 1.58 |
| ClayRoofTiles | 94.8 | 2.15 | 1.41 |
| Leather | 102.0 | 3.34 | 2.30 |
| Plaster | 29.4 | 4.71 | 4.86 |
| RoofShingles | 41.3 | 2.37 | 2.66 |
| Rubber | 80.1 | 1.64 | 1.89 |
| Metal-gray | 250.0 | 3.17 | 1.16 |
| Metal-big | 250.1 | 3.08 | 1.08 |
| Metal-far | 245.1 | 3.00 | 0.84 |
| Metal-farwide | 229.7 | 2.42 | 0.82 |
| Metal-small | 250.1 | 3.73 | 1.07 |
| Metal-t9 | 251.2 | 5.27 | 2.15 |
| Metal-t16.5 | 252.0 | 3.25 | 1.27 |
| Metal-t17.4 | 252.3 | 3.15 | 1.28 |
| Metal-lamp | 253.0 | 1.91 | 1.91 |
| SmoothPlastic-lamp | 237.4 | 0.24 | 0.24 |
| DiamondPlate-lamp | 248.2 | 27.84 | 27.84 |

# Bloom by Size

`bloom/` has a white Neon bar at night, taken the same way, as `bar-<Intensity>-<Size>-<Threshold>`; `bar-off` has the effect disabled and `bar-none` has none. `bloom/scenes.json` has the scenes.
