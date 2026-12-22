# Building

[← Back to the README](../README.md)

You need [KallistiOS](https://github.com/KallistiOS/KallistiOS) and its SH-4 toolchain (`utils/kos-chain`), [SH4ZAM](https://github.com/gyrovorbis/sh4zam) from kos-ports, plus Python 3 with numpy.

```sh
source /path/to/kos/environ.sh
python3 tools/fetch_captures.py   # download the scans listed in tools/scenes.json (about 330 MB)
make scenes                       # bake them into romdisk/*.gsp
make                              # build dcsplat.elf
make run                          # launch it in Flycast
```

`make sd` builds `dcsplat-sd.bin` for launching from an SD card in the serial-port adapter (for example from DreamShell). Copy `romdisk/*.gsp` into a `dcsplat` folder at the top of the card. The demo mounts the card itself and reads each scene when it's shown, with a loading screen (a violet scan beam of splats that fills as the file arrives), so any number of scenes fit. The program carries only the music and logo, at 3.6 MB: with ten scenes built in it was 13 MB, which DreamShell wouldn't launch. If the card can't be read, the demo says why on screen (no card, no partition, not FAT, no `dcsplat` folder).

Flycast has no SD adapter, so to try the SD build there, build some scenes in: `make sd SD_SCENES="00-plush 01-splat-garden"`. The serial port can't carry debug output while the card is mounted, so the console log stops there.

Scenes are defined in [`tools/scenes.json`](../tools/scenes.json): source file, conversion options and default camera. [`tools/preview.py`](../tools/preview.py) is a Python reference renderer with the same maths as the demo, which renders any `.gsp` to a PNG. [`tools/gallery.py`](../tools/gallery.py) bakes every scene and reports how heavily it loads the PowerVR.

## Emulator

Use Flycast's per-pixel renderer (`pvr.rend = 5`): the demo defaults to CPU presort, which hangs the per-triangle Vulkan renderer (`pvr.rend = 4`). The per-triangle renderer works for autosort (hold Start). The glass, scan plane and splats are split into small enough pieces that per-triangle sorting looks essentially the same as the hardware's per-pixel sorting. The per-pixel "OIT" renderer is more faithful, but it keeps every layer of every pixel, so in heavy scenes (the Splat Garden, the rooms) it fell to half speed on an M1, and the music then crackles as the emulator falls behind real time. On macOS, Vulkan means MoltenVK, because macOS stops at OpenGL 4.1.

## Screenshots: how these were taken

`make TARGET=dcsplat-shots.elf KOS_CFLAGS="$KOS_CFLAGS -DDCSPLAT_SHOTS"` builds a version that tours fixed camera views and prints each finished frame over the serial port as base64. [`tools/grab_shots.py`](../tools/grab_shots.py) decodes the log into PNGs. Run it in Flycast with `-config config:rend.EmulateFramebuffer=yes` so frames are written back to emulated video memory.
