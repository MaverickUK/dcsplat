# The disc

[← Back to the README](../README.md)

```sh
make disc                 # build/dcsplat.cdi (for emulators) and build/dcsplat.iso (for burning)
tools/burn_disc.sh        # burn a self-booting CD-R with cdrecord (brew install cdrtools)
```

The disc program carries no romdisk. The scenes, music and textures are files on the CD, read as needed, which frees about 10 MB of RAM. That room carries a second encoding of the music: encoding A suits an AICA decoder without a leak (as Flycast emulates it), and B a decoder that multiplies by 254/256 per sample (as KallistiOS's reference decoder does). Which one the real chip matches is untested, so hold Y on a real console and keep whichever sounds clean ([controls](controls.md)). `make disc` uses [mkdcdisc](https://gitlab.com/simulant/mkdcdisc). The burn script writes the standard two-session MIL-CD layout (a silent audio session, then the data at LBA 11702) and checks the position before writing the data. Self-booting CD-Rs need a console with MIL-CD support: PAL consoles have it, and some later US and Japanese units don't.
