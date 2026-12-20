# Why the Dreamcast suits Gaussian splatting

[← Back to the README](../README.md)

A Gaussian splat scene is millions of soft, see-through ellipsoids. A renderer turns each one into a 2D ellipse on screen and blends them **back to front**. On a PC that order has to be produced every frame by sorting every splat by depth, which is a large share of the frame's work.

The Dreamcast's PowerVR2 doesn't need that sort:

- **Per-pixel translucency sorting in hardware.** The PowerVR2 is a tile-based deferred renderer. For see-through polygons it can sort the layers itself, per pixel, inside each 32×32 tile ("autosort"). In that mode dcsplat can send the splats in any order, and the SH-4 never sorts. Intersecting surfaces come out correct too: the glass case, the scan plane and the splats all sort against each other per pixel.
- **Blending happens on-chip.** Each tile is built up in the chip's internal tile buffer, so stacking dozens of translucent layers doesn't cost external memory bandwidth for every blend.
- **The SH-4 has a small vector unit.** `ftrv` multiplies a vector by a 4×4 matrix in one instruction, and `fsrra` gives a fast reciprocal square root. The whole per-splat projection uses these, with no divides or square roots.
- **Store queues stream geometry.** Splats go straight from the CPU to the chip's Tile Accelerator through the SH-4's store queues, 32 bytes at a time, without a vertex buffer in main RAM.
- **Sprites are a native primitive.** A projected splat is a parallelogram, and the PowerVR draws one from three corners as a single sprite: 96 bytes per splat instead of 128 for a triangle strip, and one primitive instead of two.

Per-pixel sorting has a cost on the chip, so the demo can also do it the PC way: the CPU bucket-sorts the visible splats by depth (4,096 buckets over the frame's depth range), switches the PowerVR to presort mode, and submits far to near. On a real console that turned out to matter a great deal: autosort's cost grows with the square of the overlap in each tile, so presort is the default (hold Start to compare). The measurements are in [Performance](performance.md).

The limits are just as real. Translucent sorting costs grow with how many layers overlap, CPU time per splat caps the count at 60 fps, and splats lose their view-dependent colour (spherical harmonics). That's why each scene is cut to 16,000 splats, and why the demo reports what each scene costs.
