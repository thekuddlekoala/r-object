# Effect playback and timelines

Playbacks let you render particles, beams, trails, tweens, property changes, and moving parts at any timestamp `t` (seconds after the effect enters the world).

Implementation: `crates/r-object/src/scene/playback.rs` and `scene/particles.rs`. See [particles.md](particles.md) for how effects render and [video.md](video.md) for rendering full clips.

Without a playback, enabled emitters render in steady state, beams sit at rest, and trails draw nothing. With a playback, `r-object` steps the simulation at 60 Hz (1/60 s per frame, unless `frames` are specified explicitly in JSON), tracking every emitted particle's age and random streams, trail attachment history, and beam texture scroll from the frame it was enabled.

```sh
r-object render Effect.rbxm --emit VfxAttack.Shoot --time 0.3
r-object render Effect.rbxm --emit VfxAttack.Hit=20@0.1 --enable VfxAttack.Aura --disable VfxAttack.Aura@0.4 --time 0.5
r-object render Effect.rbxm --playback effect.json --time 0.25

# Combine with Lighting flashes, impact frames, and fading lights
r-object video Effect.rbxm \
  --set "Lighting.ExposureCompensation+=4@0.2" \
  --tween "Lighting.ExposureCompensation=initial@0.2+0.5" \
  --parent "VfxAttack.ImpactFrame=Lighting@0.3" \
  --parent "VfxAttack.ImpactFrame=nil@0.38" \
  --tween "VfxAttack.Brightness=0@0.4+0.9:class=Light"
```

## CLI flags

| Flag | Syntax and behavior |
|---|---|
| `--time` | Timestamp in seconds to render for `r-object render`. |
| `--playback` | Playback definition as an inline JSON string or path to a `.json` file ([schema below](#the-playback-json)). CLI flags below layer on top of it. In job JSON, pass `"playback"`. |
| `--emit` | `<path>[=<count>\|=<mode>][@<seconds>]` — Emit from every `ParticleEmitter` at or under `<path>` (empty path targets the whole scene). Pass an integer count or an [emit mode](#emit-modes) (defaults to `=attributes`). |
| `--enable` / `--disable` | `<path>[@<seconds>]` — Toggle emitters, trails, beams, lights, and Highlights under `<path>` (post effects, `Sky`, and `Atmosphere` toggle only when targeted explicitly by path or class). **CLI force-overrides win** over playback JSON switches/sets/tweens from that timestamp onward, even if reparented, until a later forced flag overrides them. Handy for bisecting parts of a recorded effect. |
| `--set` | `<path>.<Property>[+\|-]=<value>[@<seconds>]` — Set a property at `<seconds>`. Use `+=` / `-=` for values relative to the current value at that moment. |
| `--tween` | `<path>.<Property>[+\|-]=<value>[@<start>[+<duration>]][:<EasingStyle>][:<In\|Out\|InOut>][:reverses][:repeat=<n>][:delay=<s>][:class=<Class>]` — Play a `TweenService`-style tween starting at `<start>` from the current value (defaults to `1s`, `Quad`, `Out`). |
| `--parent` | `<path>=<new parent>[@<seconds>]` — Reparent an instance (`""` or `nil` removes it from the world). |

**CLI value syntax:** numbers, `true`/`false`, `#rrggbb`, `r,g,b` (0–1), JSON arrays matching playback JSON (`[0.3,0,0.3,0]` for `UDim2`, `[[0,1,0],[1,0,0]]` for `NumberSequence`), plain strings, or `initial` (reset to the value saved in the file).

**Instance paths:** dotted paths from the file root. `*` matches all children (`Lighting.*`). Quote names containing dots, brackets, or leading/trailing spaces (e.g., `Impact.FX03["Exp4 [5]"]`), matching `r-object` and `r-engine` path formatting.

## Animating Lighting and Clouds

`Lighting` and its children can be targeted like any other instance (`Lighting.<Property>`, `Lighting.<child>.<Property>`):

- Places use their own `Lighting`. Models copy `--lighting-from` if supplied, or create a default `Lighting` environment whenever a playback references `Lighting`.
- Post effects, `Sky`, and `Atmosphere` instances carried inside an effect model take effect as soon as they are parented into `Lighting` (a `Sky` or `Atmosphere` with `Enabled = false` remains inactive).
- A `parent` action targeting `Lighting` with a `class` filter moves the scene's original instances of that class out (`""`) or back (`"Lighting"`). `r-engine` recordings emit this when a cutscene temporarily swaps out a map's lighting.
- A `ParticleEmitter` parented out of the world (`""`), itself or through an ancestor, runs nothing until it is back: its particles are cleared and it emits nothing; back in the world it starts as if switched on in that frame, and an `emit` made while it was out leaves then. A `Trail`, a `Beam`, a `Fire`, a `Smoke` and a `Sparkles` behave the same way: a trail starts again from where it is back, a beam's texture scroll from 0. An `Explosion` is gone out of the world and goes off again each time it is parented back in. A `ForceField` parented in or set `Visible` after the start fades in over about 1.9 s. A trail whose attachments' part is out of the world goes on as if it were in it.
- Terrain clouds are targeted at `Workspace.Terrain.Clouds.<Property>` (`Color`, `Cover`, `Density`, `Enabled`). They initialize from `--lighting-from`, then the input file, else a disabled `Clouds` instance that a playback can enable. Video clips re-read clouds every frame.

## The playback JSON

```json
{
  "time": 0.3,
  "actions": [
    { "at": 0, "target": "Effect.Shoot", "emit": "attributes" },
    { "at": 0, "target": "Effect.Arrows", "enabled": false, "class": "Trail" },
    { "at": 0.1, "target": "Effect.Charge", "emit": 12, "timeScale": 0.5 },
    { "at": 0.2, "target": "Effect.Ring", "set": { "Transparency": 0.5, "Color": [1, 0.5, 0] } }
  ],
  "tweens": [
    {
      "target": "Effect.Sphere",
      "property": "Size",
      "keys": [
        { "at": 0, "value": [0.001, 0.001, 0.001] },
        { "at": 0.35, "value": [20, 20, 20], "easing": "Quad", "direction": "Out" }
      ]
    }
  ],
  "motion": [
    {
      "target": "Effect.Arrow",
      "relative": true,
      "keys": [
        { "at": 0, "cframe": [0, 0, 0] },
        { "at": 0.15, "cframe": [0, 0, -30], "easing": "Quad", "direction": "Out" }
      ]
    }
  ],
  "prewarm": 0
}
```

### Top-level fields

- **`time`:** Target render timestamp in seconds (for `r-object render`).
- **`prewarm`:** Seconds to pre-simulate emitters and trails that start enabled in the file before `t = 0`.
- **`frames`:** When the world updates, in seconds after the start (Studio's rendered frames, as a capture recorded them). Trails take a point at each, and every event happens at the first frame at or after its time. A moment drawn up to 0.1 ms before one of these frames is that frame, its events included: a recording writes its times rounded (0.51667 for frame 31 of 60 a second), and a clip's moment 31/60 s is that frame. `r-object` sorts the times and ignores negative ones. Default: every 1/60 s from 0.
- **`actions`:** Events firing at `at` seconds on `target` and matching descendants (optionally filtered by `class`, including subclasses):
  - `emit`: integer burst count or an [emit mode](#emit-modes). Numeric bursts may also include `cframe` (12-component world CFrame of the part/attachment at emit time) and `partSize`, as recordings write them; they are checked but not drawn from. A Roblox client spawns an `Emit`'s particles at the frame's particle step, from where the emitter is then: several emits in one frame from an attachment moved between them all leave from its last place, and a burst leaves from where the playback has its part or attachment at the burst's frame.
  - `r-object` makes at most 1,048,576 of a burst's particles, however many an `emit` or its `EmitCount` asks for, and draws at most 4,096 of an emitter's. Both limits are `r-object`'s own, not Roblox's: a burst's random streams are numbered up to there, and every particle made takes memory.
  - `enabled`: boolean toggle. A Rate emitter switched on counts `Rate` × each later frame's step and emits a particle once its count passes a whole one (Rate 60 from the second frame after it is switched on, Rate 30 every second frame from the third).
  - `timeScale`: emitter `TimeScale`.
  - `clear`: mimics `:Clear()` on emitters and trails: what was there before its frame goes, and an emitter that is switched off by the frame's end also loses the particle its `Rate` gives in that frame.
  - `textureOffset`: mimics `Beam:SetTextureOffset()`: where a beam's texture cycle stands from then on, its `TextureSpeed` going on from there (a larger offset moves the texture against a positive `TextureSpeed`; nothing on a beam without a texture).
  - `set`: map of properties to apply to `target` (or matching `class` descendants). `Enabled` and `TimeScale` set on an emitter, trail or legacy effect switch and slow it as `enabled` and `timeScale` do, that instance alone.
  - `parent`: destination path (`""` removes from world).
- **`tweens`:** Property animations over time, defined either as `keys` (keyframe segments eased by the end key's `easing` and `direction`) or `to` (TweenService-style: `at`, `duration`, `easing`, `direction`, `repeatCount`, `reverses`, `delay`). A `to` tween steps once a frame as a Roblox client steps it: the frame it is played in draws it one frame's step in, from the value the property has then; a later tween of the property takes over from what the earlier one last wrote; a set is lost in a frame the tween writes; a delay comes before every iteration, and a repeat starts again from the same value. Easing follows `TweenService:GetValue` as measured in Studio; its `Elastic` is not Penner's but `sin(13π/2·t)·2^(10(t−1))` for `In`, mirrored for `Out` and halved for `InOut`.
- **`motion`:** Animates a part's `CFrame`, a model's pivot, or an attachment's world `CFrame` (moving all descendants along with it). Set `"relative": true` to interpret keyframes relative to the target's rest transform.
- **`play`:** `true` for a recording of play (`r-engine record`'s), which `r-object` draws as a running game draws it.
- **`viewer`:** The camera the playback was watched through, as keys of `at`, `cframe` (12 components), `fov` (vertical, in degrees) and `aspect` (width over height), each holding from its moment until the next; `r-object video --camera-track` fills it. Studio updates only the emitters it could draw, so an emitter out of that camera's view neither emits nor ages. Empty (the default): every emitter runs all along.
- **`trailEye`:** Where the picture is drawn from when there is no `viewer`, as `[x, y, z]`: trails space their points by their distance from it. A render job fills it from a view's fixed camera. Default: as from up close.
- **`salt`:** A string that draws every emitter's random stream anew, as another cast of the same effect would show; `R_OBJECT_PARTICLE_SALT` sets it. Empty (the default): the same streams as every other render.

### JSON value encodings

| Roblox type | JSON form |
|---|---|
| Number / Bool / String / Content URI | JSON number / boolean / string; NaN and infinity below |
| Enum | Numeric enum item value |
| `Vector3` / `Color3` | `[x, y, z]` or `[r, g, b]` |
| `CFrame` | 12-number array `[x, y, z, R00..R22]` (or `[x, y, z]` translation) |
| `NumberSequence` | `[[t, v, envelope], ...]` |
| `ColorSequence` | `[[t, r, g, b], ...]` |
| `NumberRange` | `[min, max]` |
| `UDim2` / `UDim` | `[xScale, xOffset, yScale, yOffset]` / `[scale, offset]` |
| `Vector2` / `Rect` | `[x, y]` / `[minX, minY, maxX, maxY]` |
| `Font` (`FontFace`) | `{"family": "rbxasset://fonts/families/....json", "weight": 400, "style": 0}`: weight the `Enum.FontWeight` value (100 to 900), style the `Enum.FontStyle` value (0 Normal, 1 Italic) |
| Instance Ref | Dotted path string, or `null` |
| Relative / Reset | `{"add": 4}` (offset from current value), `{"initial": true}` (file default) |

Properties are strictly type-checked: passing an incompatible value fails the render with an error listing accepted forms. Legacy content string properties and newer `Content` properties alias to the same underlying value (`Image`/`ImageContent`, `Texture`/`TextureContent`, `MeshId`/`MeshContent`, etc.).

Recordings produced by `r-engine` from `.luau` scripts use this exact JSON format (plus recorded frame timestamps); see [scripts.md](scripts.md). A client's recording also keeps its players and what Roblox draws over the game for them, as plain `set` and `parent` actions on roots of its `scene.rbxm`:

- `~Players` (a `Players`): every `Player`, the local one first, with `Character` and `Team` (references), `TeamColor`, `Neutral` and its `leaderstats`; the playback sets `Character`, `Team`, `TeamColor`, `Neutral` and each player's `DisplayName` (at its first frame) on `~Players.<name>`, and parents a player that joins or leaves. `r-object` draws name tags for the local player's character ([render.md](render.md), names over heads) and Roblox's player list with the local player's name and stats.
- `~Teams` (a `Teams`): the teams.
- `~StarterGui` (a `StarterGui`): the core GUI switches the game turned, as Bool properties (`Chat`, `PlayerList`, `Health`, `TopbarEnabled`, ...) and sets of them. `r-object` draws Roblox's own GUI as they say ([render.md](render.md), Roblox's own GUI).
- Every `Humanoid` keeps its live `Health` (`Health_XML` in the file, then sets of `Health` and `MaxHealth`).

A recording from `r-engine` v0.15.0 or older holds the local player alone and no switches or health; it is drawn with the defaults (everything on, full health).

### NaN and infinity

A number that is NaN or infinite is written as the string `"nan"`, `"inf"` or `"-inf"`, alone or in place of any number of an array or keypoint (`"Rotation": "nan"`, `"Position": ["inf", 20, 0, 20]`), and as a camera key's `fov`. A string property keeps these as text.

GUI objects and their modifiers draw them as a Roblox client does (measured on a rendered 0.747 client). A modifier property outside this table (a `UIShadow`'s, a `UIFlexItem`'s), unmeasured, reads 0:

| Holding the value | Drawn |
|---|---|
| `Size`; `Position`, `AnchorPoint` NaN, `Rotation` (outside a layout); `UIScale.Scale` NaN | nothing of the object or its descendants |
| `Size` under a layout; a layout's `Padding` or `CellPadding` | none of the layout's items |
| `AnchorPoint` infinite | as 1 or 0 |
| `UIScale.Scale` `inf` / `-inf` | as 1000 / 0 |
| `BackgroundTransparency`, `ImageTransparency`, `GroupTransparency` | NaN and `inf` as 1, `-inf` as 0 |
| `TextTransparency`, `TextStrokeTransparency` | no text or no text stroke |
| A `Color3` channel | 0 (black) |
| `UICorner` radius | fully rounded; `-inf` square |
| `UIStroke.Thickness` / `Transparency` | no stroke |
| `UIGradient.Rotation` or `Offset` | its first colour and transparency all over |
| `UIPadding` left or top NaN | content padded by the parent's width or height |
| `UIPadding` right or bottom, or any side infinite | no content |
| `UIAspectRatioConstraint.AspectRatio` NaN | nothing of the object |

A camera's field of view is clamped as Roblox clamps it: `inf` is 120 and `-inf` is 1. `"nan"` holds the field of view before it (70 for a track's first key), as Roblox ignores a written NaN. Elsewhere (parts, lights, effects) a set holding one of these is passed over and the property keeps the value it had.

## A recording drawn as it is made (`scene::live`)

A program that runs a game and draws it while it runs (r-interface's `r-interface play`:
[its docs/play.md](https://github.com/Anime-Vanguards/r-interface/blob/main/docs/play.md)) hands each frame of a
streaming `r-engine` recorder to `r_object::scene::live::Live`: `push` takes a take's new instances (a model file and the paths
they go under), the references it completes, its new playback entries (each target's keys go on its track) and the
camera's new keys; `scene` gives the scene of the latest frame and `camera` its camera. The scene is the one `r-object video`
draws from the written recording at that frame's moment (`--camera-track` its `camera.json`): the recording so far is
resolved as a clip resolves a moment, resuming the history's scans from the frame before, so earlier frames are never
stepped again. `render::r_interface::draw_in_process` has `r-object`'s GUIs drawn by such a program itself instead of an `r-interface`
checkout.

## Emit modes

Many Roblox VFX models store timing in attributes on each `ParticleEmitter`: `EmitCount`, `EmitDelay`, and `EmitDuration`. An `emit` action or `--emit` flag supports four modes (`scene::playback::ByAttributes`). All delays snap to the first frame at or after the delay elapses:

| Mode | Behavior |
|---|---|
| `attributes` *(default)* | Emits `EmitCount` (default `5`) after `EmitDelay` (default `0`). Enables the emitter from the call until `EmitDuration` (default `0`, immediately turning off emitters that started enabled in the file). Default for `render --emit <path>` and `video`. |
| `immediate` | Same as `attributes`, but ignores `EmitDelay` and fires `EmitCount` immediately. |
| `cutscene` | After `EmitDelay`, if `EmitDuration > 0` enables the emitter for that duration (no burst); otherwise bursts `EmitCount` (default `16`, matching `ParticleEmitter:Emit()`). Leaves already-enabled file emitters running. |
| `delayed` | Matches Studio calibration capture timing: waits `EmitDelay`, emits `EmitCount` (default `5`), then enables for `EmitDuration` if `> 0`. |

## Calibrating playbacks against Studio

Use `r-object studio calibrate` to verify effect playback frame by frame against Studio ([parity.md](parity.md)):
- `vfx-attack:<bundle.rbxm>|auto:<effect path>[|move|still][|<moment>,...]`
- `vfx-emitter:<bundle>|<emitter path>|<moment>|<variants>`
- `exposure:<timeline experiment>`

