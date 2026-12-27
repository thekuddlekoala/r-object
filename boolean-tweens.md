# How TweenService tweens a boolean (Enabled)

Roblox Studio 0.751.0.7511593, macOS 26.7.3, playtest, server. Each line: a tween of `Enabled` beside a tween of a
NumberValue from 0 to 1 with the same TweenInfo, read after every Heartbeat; each change with the number's value and the
seconds since Play. Two takes.

| Tween | Take 1 | Take 2 |
|---|---|---|
| ParticleEmitter, true to false, 1 s, Linear | false at 1.0000 (1.031 s) | false at 1.0000 (0.999 s) |
| ParticleEmitter, false to true, 1 s, Linear | true at 0.0163 (0.016 s) | true at 0.0163 (0.016 s) |
| ParticleEmitter, true to false, 1 s, Back Out (goes past 1) | false at 1.0000 (1.000 s) | false at 1.0000 (1.000 s) |
| Beam, true to false, 0.5 s, Linear, reverses | never false | never false |
| Fire, false to true, 0.5 s, Linear, reverses | true at 0.0325 (0.017 s), false at 0.0000 (1.017 s) | true at 0.0324 (0.016 s), false at 0.0000 (1.017 s) |
| Trail, true to false, 0.5 s, Linear, repeat 1 | false at 1.0000 (0.516 s), true at 0.0334 (0.533 s), false at 1.0000 (1.033 s) | false at 1.0000 (0.517 s), true at 0.0336 (0.533 s), false at 1.0000 (1.033 s) |
| Smoke, false to true, 1 s, Quad Out | true at 0.0321 (0.017 s) | true at 0.0331 (0.016 s) |

A boolean is true at every step but one that is exactly at false.
