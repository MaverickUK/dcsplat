<p align="center"><img src="docs/logo.png" alt="dcsplat" width="640"></p>

**Real-time 3D Gaussian splatting on the Sega Dreamcast.**

dcsplat renders real-world Gaussian splat captures (scanned objects, a garden, a living room) on 1998 hardware: a 200 MHz SH-4 CPU and a PowerVR2 graphics chip, with 16 MB of RAM and 8 MB of video memory. Each scene is up to 16,000 splats, lit by a moving light, shown in a glass display case on a bump-mapped marble plinth, with scan-line transitions between scenes.

<p align="center"><img src="docs/screenshots/plush.png" width="640" alt="A plush toy on a sled, rendered from Gaussian splats inside a glass display case on a marble plinth with an engraved brass plaque"></p>

All screenshots are real frames from the Flycast emulator, captured by the demo itself (see [Building](docs/building.md#screenshots-how-these-were-taken)). It also runs on a real PAL Dreamcast, launched from an SD card: see [Performance](docs/performance.md) for what the hardware measured.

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
| ![Jellyfish](docs/screenshots/jellyfish.png) | ![Fireworks](docs/screenshots/fireworks.png) | ![Aurora](docs/screenshots/aurora.png) |
| Jellyfish (procedural) | Fireworks (procedural) | Aurora (procedural) |

The procedural scenes are built from maths by [`tools/procedural_scenes.py`](tools/procedural_scenes.py), so they need no download. The scenes range from light to very heavy work for the graphics chip, so the demo doubles as a stress test. A single object puts thousands of splats into a few screen tiles. A room puts big, close splats over every pixel.

## More

| Page | What's in it |
|---|---|
| [Why the Dreamcast suits Gaussian splatting](docs/why-dreamcast.md) | The PowerVR2's per-pixel sorting, store queues, sprites and the SH-4's vector unit |
| [How it works](docs/how-it-works.md) | The offline tools, the per-splat maths, lighting, the glass case, plinth, music and camera |
| [Performance](docs/performance.md) | Real-console measurements: sorting, fill rate, texture size, resolution |
| [Controls](docs/controls.md) | Every button, attract mode and the benchmark |
| [Building](docs/building.md) | Toolchain, scenes, the SD-card build, the emulator and screenshots |
| [The disc](docs/disc.md) | Building and burning a self-booting CD-R |

## Credits and licences

dcsplat's own code is under the [MIT licence](LICENSE).

The splat captures are **not** included, and their licences are not MIT. `fetch_captures.py` downloads them from:

- [cakewalk/splat-data](https://huggingface.co/cakewalk/splat-data): plush, sneaker.
- [dylanebert/3dgs](https://huggingface.co/datasets/dylanebert/3dgs): bonsai, bicycle, kitchen, garden, room, playroom.

These are trained from the Mip-NeRF 360 and Deep Blending research datasets, and the original 3D Gaussian Splatting work is licensed for non-commercial use. The sneaker capture shows a brand logo. Check each source's terms before distributing anything built from them.

Built on [KallistiOS](https://github.com/KallistiOS/KallistiOS), with the SH-4 maths done by [SH4ZAM](https://github.com/gyrovorbis/sh4zam), and tested in [Flycast](https://github.com/flyinghead/flycast) and on a PAL Dreamcast. Gaussian splatting comes from Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (SIGGRAPH 2023). The `.splat` format is from [antimatter15/splat](https://github.com/antimatter15/splat).
