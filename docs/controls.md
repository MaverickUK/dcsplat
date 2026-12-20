# Controls

[← Back to the README](../README.md)

| Button | Action |
|---|---|
| A | Automatic camera on/off (stick or triggers take over) |
| A (hold 1 s) | Resolution 640×480 ↔ 320×240 (a quarter of the pixels for the fill-rate-bound PowerVR) |
| B (tap) | On-screen stats on/off (presses shorter than 40 ms are ignored; the stats' `GL` count shows how many) |
| B (hold 1 s) | Music on/off |
| X (tap) | Glass case on/off |
| X (hold 1 s) | Splat extent 2.0σ ↔ 2.5σ (2.5σ keeps more of each splat's tail, for about 35% more fill) |
| Y (tap) | Light mode |
| Y (hold 1 s) | Music encoding A ↔ B (disc only; see [The disc](disc.md)) |
| Start or A on the title screen | Start the demo (other buttons don't leave the title, so the jingle plays out) |
| Y on the title screen | Benchmark |
| Start (tap) | Splat size (1×, ½×, ¼×) to see individual Gaussians |
| Start (hold 1 s) | Switch translucency sorting: PowerVR autosort ↔ CPU presort |
| D-pad left/right | Previous/next scene |
| D-pad up/down | Detail: target 30, 20, 15 (default) or 10 fps, or every splat |
| Stick, L/R triggers | Orbit, zoom |
| A+B+X+Y+Start | Quit |

With no input, attract mode plays one loop of camera shots per scene and moves on.

## Benchmark

Press Y on the title screen. Every scene is measured from its default camera for 3 seconds, first all of them in PowerVR autosort, then all in CPU presort, with a table after each pass: frame rate, CPU time, PowerVR render time and tile-list overflow. Photograph the tables. The autosort table comes first, so its numbers survive even if presort misbehaves.
