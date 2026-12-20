<p align="center"><img src="docs/logo.png" alt="dcsplat" width="640"></p>

**Real-time 3D Gaussian splatting on the Sega Dreamcast.**

dcsplat renders real-world Gaussian splat captures (scanned objects, a garden, a living room) on 1998 hardware: a 200 MHz SH-4 CPU and a PowerVR2 graphics chip, with 16 MB of RAM and 8 MB of video memory. Each scene is up to 16,000 splats, lit by a moving light, shown in a glass display case on a bump-mapped marble plinth, with scan-line transitions between scenes.

<p align="center"><img src="docs/screenshots/plush.png" width="640" alt="A plush toy on a sled, rendered from Gaussian splats inside a glass display case on a marble plinth with an engraved brass plaque"></p>

All screenshots are real frames from the Flycast emulator, captured by the demo itself (see [Screenshots](#screenshots-how-these-were-taken)). Results on real hardware are still to come.

## Scenes

| | | |
|:-:|:-:|:-:|
| ![Title screen](docs/screenshots/title.png) | ![Plush close-up](docs/screenshots/plush-closeup.png) | ![Procedural splat garden](docs/screenshots/splat-garden.png) |
| Title screen | Plush, close up | Splat Garden (procedural) |
| ![Sneaker](docs/screenshots/sneaker.png) | ![Bonsai](docs/screenshots/bonsai.png) | ![Bicycle and bench](docs/screenshots/bicycle.png) |
| Sneaker | Bonsai | Bicycle and Bench |
| ![Kitchen table](docs/screenshots/kitchen.png) | ![Garden table](docs/screenshots/garden-table.png) | ![Garden, wide](docs/screenshots/garden-wide.png) |
| Kitchen Table | Garden Table | Garden, Wide |
| ![Living room](docs/screenshots/living-room.png) | ![Living room, lit](docs/screenshots/living-room-lamp.png) | ![Playroom](docs/screenshots/playroom.png) |
| Living Room (enclosed) | Living Room, diffuse light | Playroom (enclosed) |

The scenes range from light to very heavy work for the graphics chip, so the demo doubles as a stress test. A single object puts thousands of splats into a few screen tiles. A room puts big, close splats over every pixel.

## Why the Dreamcast suits Gaussian splatting

A Gaussian splat scene is millions of soft, see-through ellipsoids. A renderer turns each one into a 2D ellipse on screen and blends them **back to front**. On a PC that order has to be produced every frame by sorting every splat by depth, which is a large share of the frame's work.

The Dreamcast's PowerVR2 doesn't need that sort:

- **Per-pixel translucency sorting in hardware.** The PowerVR2 is a tile-based deferred renderer. For see-through polygons it can sort the layers itself, per pixel, inside each 32×32 tile ("autosort"). dcsplat sends the splats in any order, and the SH-4 never sorts. Intersecting surfaces come out correct too: the glass case, the scan plane and the splats all sort against each other per pixel.
- **Blending happens on-chip.** Each tile is built up in the chip's internal tile buffer, so stacking dozens of translucent layers doesn't cost external memory bandwidth for every blend.
- **The SH-4 has a small vector unit.** `ftrv` multiplies a vector by a 4×4 matrix in one instruction, and `fsrra` gives a fast reciprocal square root. The whole per-splat projection uses these, with no divides or square roots.
- **Store queues stream geometry.** Splats go straight from the CPU to the chip's Tile Accelerator through the SH-4's store queues, 32 bytes at a time, without a vertex buffer in main RAM.
- **Sprites are a native primitive.** A projected splat is a parallelogram, and the PowerVR draws one from three corners as a single sprite: 96 bytes per splat instead of 128 for a triangle strip, and one primitive instead of two.

Per-pixel sorting has a cost on the chip, so the demo can also do it the PC way: the CPU bucket-sorts the visible splats by depth (4,096 buckets over the frame's depth range), switches the PowerVR to presort mode, and submits far to near. On a real console that turned out to matter a great deal. Autosort's cost grows with the square of the overlap in each tile, and the PowerVR's render time with thousands of overlapping splats was:

| Splats | Autosort | CPU presort |
|---|---|---|
| 1,000 | 64 ms | 33 ms |
| 4,000 | 284 ms | 66 ms |
| 8,000 | 560 ms | 124 ms |
| 15,500 | 1,049 ms | 216 ms |

So presort is the default (hold Start to compare). Flycast reports about 7 ms for all of these: it doesn't model the PowerVR's fill rate or sorting cost at all.

Even presorted, the chip is fill-rate bound at about 13 µs per splat, because every splat is a large, soft, blended quad. Splats are stored most important first, so the demo measures the real render time every frame and draws as many as fit a target frame rate: 15 fps by default, or 10, 20 or 30, or every splat, on the D-pad.

A self-test build then measured what makes a splat cheaper to draw (PowerVR render time in ms, at a fixed camera, on a PAL console):

| Change | 4,000 splats | All, Plush on a Sled | All, Splat Garden |
|---|---|---|---|
| Original (64×64 texture, 2.5σ, 640×480) | 76 | 154 | 210 |
| 2.0σ quad instead of 2.5σ | 57 | 117 | 148 |
| 16×16 texture instead of 64×64 | 34 | 59 | 113 |
| Point sampling instead of bilinear | 62 | 124 | 174 |
| 320×240 | 28 | 64 | 84 |
| All of the above, and a size cap | 10 | 21 | 25 |

The texture was the surprise: a 64×64 texture doesn't fit the PowerVR's texture cache, and the 16×16 one looks the same once it's stretched over a soft splat. The demo now defaults to the 16×16 texture and 2.0σ quads (the texture is rebuilt for each extent, so it still fades to nothing at the quad's edge). Point sampling shows the texels, so it stays off. 320×240 is a held A away.

The limits are just as real. Translucent sorting costs grow with how many layers overlap, CPU time per splat caps the count at 60 fps, and splats lose their view-dependent colour (spherical harmonics). That's why each scene is cut to 16,000 splats, and why the demo reports what each scene costs.

## How it works

### Offline: `tools/`

1. **Import.** [`make_scene.py`](tools/make_scene.py) reads a standard 3D Gaussian Splatting `.ply` or an antimatter15-style `.splat` file, or builds the procedural scene.
2. **Level and frame.** `--auto-level` finds the floor or table the capture sits on (RANSAC, using only planes with the whole scene on one side), turns it level, and centres the subject.
3. **Choose the 16,000 splats that matter.** Splats are ranked by opacity × screen area and the most important are kept. `--keep-radius` crops the background away from the subject first. Scenes in a glass case drop the few stray "floaters" outside the case.
4. **Factor each covariance.** Each splat's 3×3 covariance Σ is stored as a factor M with Σ = M·Mᵀ (its axes scaled by their standard deviations). The spare fourth float of each column holds a lighting normal: the splat's shortest axis, scaled by how flat it is.
5. **Write `.gsp`.** A 96-byte header (title, default camera, bounds, flags) plus 64 bytes per splat, which is two SH-4 cache lines.

### Per frame, on the SH-4: `src/main.c`

For each splat:

1. Transform the centre to camera space with one `ftrv`, and skip it if it's behind the camera or off screen.
2. Rotate M's three columns into camera space (three more `ftrv`), apply the perspective Jacobian, and sum the result into the 2D screen covariance (EWA splatting), plus a small low-pass term.
3. Take the 2×2 eigen-decomposition in closed form to get the ellipse's axes. Square roots are `x · fsrra(x)`.
4. Emit one sprite: a parallelogram 2.0σ in each direction, textured with a Gaussian falloff and tinted with the splat's colour and opacity, and send it to the Tile Accelerator through the store queues.

The PowerVR does the rest, including all the sorting.

### On top of the splats

- **Lighting (Y cycles the modes):**

  | Mode | How it works |
  |---|---|
  | Baked | The captured colours, unchanged |
  | Fog headlamp | The PowerVR's table fog, at no CPU cost |
  | Point glow | Additive glow from the light, in the offset colour |
  | Diffuse | The scene dimmed, then each splat lit by its normal and distance from the light |
  | Diffuse + fog | Both together |

  Diffuse lighting depends only on the light, so it's cached and a quarter of the splats are relit each frame. That cut its cost from +9 ms to about +2.7 ms.
- **Display case:** about 170 small glass polygons with a Fresnel-style edge fade and metal edges, all in the translucent list so they sort against the splats.
- **Plinth:** a chamfered octagonal prism of procedural marble, using the PowerVR2's **hardware bump mapping**. A bump pass encodes the light direction per vertex in the offset colour, then a colour pass multiplies the marble on top.
- **Plaques:** two raised brass plaques, front and back, engraved with the scene's title. Their texture and bump map are generated at scene load.
- **Scan-line transitions:** the old scene dissolves top-down under a glowing scan plane, the next one loads while the screen is empty, then it builds up again from the bottom. The splat loop is compiled with and without the scan test, so normal frames pay nothing for it.
- **Title jingle:** a 6.5-second chime in the same style as the music: a slow, soft bell arpeggio over a Dmaj9 swell that eases away into its reverb. It plays once as the title appears, through the same ADPCM stream as the music: the stream plays the jingle, then near-silence, then switches to the loop. A separate one-shot sound-effect voice slowed Flycast to a crawl.
- **Ambient music:** an original 64-second loop, composed and synthesised by [`tools/make_music.py`](tools/make_music.py): a four-chord cycle in D with detuned pads, FM bells and reverb. Every oscillator is rounded to a whole number of cycles per loop and the reverb is a circular convolution, so the loop is seamless. It's encoded to AICA 4-bit ADPCM (1.4 MB) by [`tools/aica_adpcm.py`](tools/aica_adpcm.py). That's a closed-loop encoder matched to the hardware decoder, which reaches about 45 dB of signal-to-noise. It encodes the loop twice in a row and keeps the second pass, so the decoder's state at the loop start equals its state at the end, and the wrap can't glitch. The sound chip streams it. One AICA voice can only loop about 3 seconds, so the SH-4 refills a small sound-RAM buffer straight from the romdisk, at about 22 KB/s.
- **Camera director:** five shots (wide orbit, push in, crane up, low sweep, pull back), eased together with a slight handheld sway. Rooms keep the camera inside the walls, and cases keep it outside the glass.

## Performance

In Flycast, plush scene, 15,500 splats, diffuse lighting:

| | CPU per frame |
|---|---|
| First version (C, `fdiv`/`fsqrt`, triangle strips) | 25.0 ms |
| `ftrv` covariance factor, `fsrra`, sprites, 2.5σ quads | 19.0 ms |
| Diffuse lighting, recomputed every frame | 28.6 ms |
| Diffuse lighting, cached (¼ relit per frame) | 21.4 ms |

Flycast's timings come from its CPU emulation, not from real hardware. It doesn't model cache misses or slow instructions, and it doesn't time the graphics chip's translucency sorting at all. Real-hardware numbers will be added here.

## Controls

| Button | Action |
|---|---|
| A | Automatic camera on/off (stick or triggers take over) |
| A (hold 1 s) | Resolution 640×480 ↔ 320×240 (a quarter of the pixels for the fill-rate-bound PowerVR) |
| B (tap) | On-screen stats on/off (presses shorter than 40 ms are ignored; the stats' `GL` count shows how many) |
| B (hold 1 s) | Music on/off |
| X (tap) | Glass case on/off |
| X (hold 1 s) | Splat extent 2.0σ ↔ 2.5σ (2.5σ keeps more of each splat's tail, for about 35% more fill) |
| Y (tap) | Light mode |
| Y (hold 1 s) | Music encoding A ↔ B (disc only; see below) |
| Start or A on the title screen | Start the demo (other buttons don't leave the title, so the jingle plays out) |
| Y on the title screen | Benchmark |
| Start (tap) | Splat size (1×, ½×, ¼×) to see individual Gaussians |
| Start (hold 1 s) | Switch translucency sorting: PowerVR autosort ↔ CPU presort |
| D-pad left/right | Previous/next scene |
| D-pad up/down | Detail: target 30, 20, 15 (default) or 10 fps, or every splat |
| Stick, L/R triggers | Orbit, zoom |
| A+B+X+Y+Start | Quit |

With no input, attract mode plays one loop of camera shots per scene and moves on.

### Benchmark

Press Y on the title screen. Every scene is measured from its default camera for 3 seconds, first all of them in PowerVR autosort, then all in CPU presort, with a table after each pass: frame rate, CPU time, PowerVR render time and tile-list overflow. Photograph the tables. The autosort table comes first, so its numbers survive even if presort misbehaves.

## The disc

```sh
make disc                 # build/dcsplat.cdi (for emulators) and build/dcsplat.iso (for burning)
tools/burn_disc.sh        # burn a self-booting CD-R with cdrecord (brew install cdrtools)
```

The disc program carries no romdisk. The scenes, music and textures are files on the CD, read as needed, which frees about 10 MB of RAM. That room carries a second encoding of the music: encoding A suits an AICA decoder without a leak (as Flycast emulates it), and B a decoder that multiplies by 254/256 per sample (as KallistiOS's reference decoder does). Which one the real chip matches is untested, so hold Y on a real console and keep whichever sounds clean. `make disc` uses [mkdcdisc](https://gitlab.com/simulant/mkdcdisc). The burn script writes the standard two-session MIL-CD layout (a silent audio session, then the data at LBA 11702) and checks the position before writing the data. Self-booting CD-Rs need a console with MIL-CD support: PAL consoles have it, and some later US and Japanese units don't.

## Building

You need [KallistiOS](https://github.com/KallistiOS/KallistiOS) and its SH-4 toolchain (`utils/kos-chain`), plus Python 3 with numpy.

```sh
source /path/to/kos/environ.sh
python3 tools/fetch_captures.py   # download the scans listed in tools/scenes.json (about 330 MB)
make scenes                       # bake them into romdisk/*.gsp
make                              # build dcsplat.elf
make run                          # launch it in Flycast
```

`make sd` builds `dcsplat-sd.bin` for launching from an SD card (for example from DreamShell): the program with every baked scene and the music in a romdisk, all held in the Dreamcast's 16 MB of RAM. The ten scenes take about 10 MB and leave about 1.2 MB free (the program prints the free memory at start-up), so that is about the limit. More scenes would have to be read from the disc or the SD card as they're needed.

Scenes are defined in [`tools/scenes.json`](tools/scenes.json): source file, conversion options and default camera. [`tools/preview.py`](tools/preview.py) is a Python reference renderer with the same maths as the demo, which renders any `.gsp` to a PNG. [`tools/gallery.py`](tools/gallery.py) bakes every scene and reports how heavily it loads the PowerVR.

### Emulator

Use Flycast's per-pixel renderer (`pvr.rend = 5`): the demo defaults to CPU presort, which hangs the per-triangle Vulkan renderer (`pvr.rend = 4`). The per-triangle renderer works for autosort (hold Start). The glass, scan plane and splats are split into small enough pieces that per-triangle sorting looks essentially the same as the hardware's per-pixel sorting. The per-pixel "OIT" renderer is more faithful, but it keeps every layer of every pixel, so in heavy scenes (the Splat Garden, the rooms) it fell to half speed on an M1, and the music then crackles as the emulator falls behind real time. On macOS, Vulkan means MoltenVK, because macOS stops at OpenGL 4.1.

### Screenshots: how these were taken

`make TARGET=dcsplat-shots.elf KOS_CFLAGS="$KOS_CFLAGS -DDCSPLAT_SHOTS"` builds a version that tours fixed camera views and prints each finished frame over the serial port as base64. [`tools/grab_shots.py`](tools/grab_shots.py) decodes the log into PNGs. Run it in Flycast with `-config config:rend.EmulateFramebuffer=yes` so frames are written back to emulated video memory.

## Credits and licences

dcsplat's own code is under the [MIT licence](LICENSE).

The splat captures are **not** included, and their licences are not MIT. `fetch_captures.py` downloads them from:

- [cakewalk/splat-data](https://huggingface.co/cakewalk/splat-data): plush, sneaker.
- [dylanebert/3dgs](https://huggingface.co/datasets/dylanebert/3dgs): bonsai, bicycle, kitchen, garden, room, playroom.

These are trained from the Mip-NeRF 360 and Deep Blending research datasets, and the original 3D Gaussian Splatting work is licensed for non-commercial use. The sneaker capture shows a brand logo. Check each source's terms before distributing anything built from them.

Built on [KallistiOS](https://github.com/KallistiOS/KallistiOS) and tested in [Flycast](https://github.com/flyinghead/flycast). Gaussian splatting comes from Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (SIGGRAPH 2023). The `.splat` format is from [antimatter15/splat](https://github.com/antimatter15/splat).
