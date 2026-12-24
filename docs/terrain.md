# Terrain

r-object draws a Terrain's voxels as a smooth surface, with its water and grass (`crates/r-object/src/scene/terrain.rs`).
The rules follow Roblox's documentation (the Terrain class page, the Environmental terrain and Custom terrain materials guides).
Where the documentation leaves a detail open, the choice below is our own and is marked so.

## Where the voxels come from

- A place file keeps its terrain in `Terrain.SmoothGrid`. That format is not documented, so r-object does not read it: the
  scene names the terrain as not drawn.
- A recording written by r-engine's recorder (a `.luau` script, `r-interface play --session`) carries a `Terrain` at the top of
  `scene.rbxm` with the Terrain's look (Decoration, GrassLength, MaterialColors, WaterColor, WaterReflectance, WaterTransparency,
  WaterWaveSize, WaterWaveSpeed), the Workspace's `GlobalWind`, and the voxels in `RVoxels`. Later changes are playback actions
  on the target `Terrain`, binary values as base64 text.
- A scene drawn while it is recorded (`r-interface play`) gets the same Terrain without `RVoxels`. Its takes bring the voxels
  instead, in the RVoxels form below with only the chunks whose cells changed (one that emptied as all Air) and every slot entry.
  Cell edits rebuild the surface locally. Changing just a slot's base material can reuse the surface when its tint and
  grass stay the same.
- The recorded `GlobalWind` also drives the recording's particles (ParticleEmitter.WindAffectsDrag), with or without voxels.

## RVoxels

A BinaryString, little-endian:

| field | bytes |
|---|---|
| magic | `RTV1` |
| slot entries | u8 count, then per entry: u8 slot, u16 base material (`Enum.Material` value), u8 red, green, blue, u8 flags (1: cleared), u8 name length, the MaterialVariant name |
| chunks | u32 count, then per chunk: three i32 chunk coordinates (a chunk is 16 cells a side), then runs covering its 4096 cells in the order `(x * 16 + y) * 16 + z`: u16 length, u8 slot, u8 solid occupancy, u8 liquid occupancy (0 to 255 for 0 to 1) |

Cell `(x, y, z)` spans `4x` to `4x + 4` studs on each axis; cells past ±32000 (Terrain.MaxExtents) are dropped.

## Slots and colours

- Slot 0 is Air (draws nothing), 1 is Water, 2 to 22 the default materials, 23 to 63 custom materials. Which default material
  sits in which slot is not documented: r-object uses the order of the MaterialColors blob, Grass first (own).
- A default slot draws its MaterialColors colour; with default colours these are the colour key table of the Environmental
  terrain guide. A slot entry (SetMaterialSlot) draws its tint, also over a default slot. A cleared or unset slot draws bright
  purple, 255, 0, 255 (the shade is our own).
- Without a MaterialVariant or base material override, both default and custom slots show their base material's maps.
  [SetMaterialSlot](https://create.roblox.com/docs/reference/engine/classes/Terrain#SetMaterialSlot) supplies the tint for
  a configured slot, even when its variant is missing. Other default slots use MaterialColors. The maps are the 2022 ones
  from the Materials guide regardless of MaterialService.Use2022Materials. They tile every 8 studs, projected along the
  axis the surface faces most (own until measured). Water keeps its own look.
- In a place without the 2022 materials (`MaterialService.Use2022Materials` off, or not saved) Studio's terrain has textures of
  its own, which Roblox publishes no asset ids for. r-object draws the 2022 maps' pattern in the mean colour Studio shows
  (`scene/terrain/old_materials.rs`, measured in Studio 0.751). There a colour does not multiply the texture: it moves it from
  the material's default colour by hue, saturation and value, the last two at most doubled. Any grey makes the material grey,
  and red Grass is pink. A slot with a MaterialVariant is not changed.
- A slot whose MaterialVariant is in the place (the one it names, else its base material's override) is drawn with the variant's
  maps, StudsPerTile and MaterialPattern in the slot's tint. A TerrainDetail in the variant replaces them on its face: Top, Side
  or Bottom. Each quad of the surface is the side of one cell, and its triangles take that cell's slot (Terrain: "the material of
  the cell") and the face their normal is nearest to (own), so two materials meet at their cells' common side, unblended. A default slot whose colour was not set takes its variant untinted (own).

## Shape, water and grass (our own where the docs say nothing)

- The surface is a surface net over the solid occupancy sampled at the cell centres, crossing at 0.5; normals follow the field.
- Water is the surface between liquid cells and air. Its light was measured in Studio 0.751 (`shade_water` and `water_opacity` in
  `shaders/mesh.wgsl`):
  - WaterColor takes the sun's light whatever the sun's angle.
  - WaterTransparency mixes it, in linear light, with what is behind it. Every stud under the water takes 0.00048 from the
    transparency, counted to 500 studs from the camera. The water closes from 250 studs away to 500, where nothing shows through.
  - WaterReflectance times 0.31 seen from above, up to 1 at grazing views, gives way to the sky.
  - Parts with Transparency and Glass do not show through it, as in Studio.
  - Ripples bend what is behind it by up to 0.05 of the picture's width and height, whatever the depth or distance (from graphics
    quality level 16, as Glass). They turn the sky's reflection by a quarter of their lean, and break the sun's highlight into
    glints. The glints fade with the view depth to none where the level stops lighting parts per pixel: 73 studs at level 7, 257 at
    10, 1,200 from 19, and none through 4. The ripples are a loop of 24 normal maps in the user's Studio install, read from there at
    run time: without an install the water is smooth and has no glints. A tile is 20 studs wide, moved by its own tenths of a
    tile at each corner of the 4-stud grid. Studio's are fixed by the place too: filling the same cells again gives the same
    picture. How it draws them is not known, so here they are a hash of the corner, and a place does not look pixel by pixel as in Studio.
  - The ripples run through 1.2 maps a second per WaterWaveSpeed, blended into one another in eighths, and stand still at 0.
    WaterWaveSize does not change them. A scene at a given time always draws the same ripples.
- Waves move the water's top 1.27 studs up and down per WaterWaveSize (at most 1). They stand along Z and go towards -X,
  WaterWaveSpeed studs a second (at most 100), and are 85 studs times the root of WaterWaveSize long both ways, drawn in 64 steps
  per cycle. They do not turn the water's normals. (Studio 0.751; the documentation gives the size as the most in studs and the speed
  as times a minute.) The sides of the water keep the ripples of the axis they face (own).
- With Decoration on, each upward-facing Grass triangle grows blades in its own slot's tint, even at a boundary with another
  material. There are 1.5 blades per square stud, GrassLength studs tall (0.1 to 1).
  They sway gently with no wind and lean along GlobalWind as it grows.
