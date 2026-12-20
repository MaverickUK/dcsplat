# Performance

[← Back to the README](../README.md)

## On a real console

Measured on a PAL Dreamcast over VGA, with the demo's self-test builds. Render times are the PowerVR's, from its own counters.

### Translucency sorting

PowerVR render time with thousands of overlapping splats:

| Splats | Autosort | CPU presort |
|---|---|---|
| 1,000 | 64 ms | 33 ms |
| 4,000 | 284 ms | 66 ms |
| 8,000 | 560 ms | 124 ms |
| 15,500 | 1,049 ms | 216 ms |

So presort is the default (hold Start to compare). Flycast reports about 7 ms for all of these: it doesn't model the PowerVR's fill rate or sorting cost at all.

Even presorted, the chip is fill-rate bound at about 13 µs per splat, because every splat is a large, soft, blended quad. Splats are stored most important first, so the demo measures the real render time every frame and draws as many as fit a target frame rate: 15 fps by default, or 10, 20 or 30, or every splat, on the D-pad.

### What makes a splat cheaper

PowerVR render time in ms, at a fixed camera:

| Change | 4,000 splats | All, Plush on a Sled | All, Splat Garden |
|---|---|---|---|
| Original (64×64 texture, 2.5σ, 640×480) | 76 | 154 | 210 |
| 2.0σ quad instead of 2.5σ | 57 | 117 | 148 |
| 16×16 texture instead of 64×64 | 34 | 59 | 113 |
| Point sampling instead of bilinear | 62 | 124 | 174 |
| 320×240 | 28 | 64 | 84 |
| All of the above, and a size cap | 10 | 21 | 25 |

The texture was the surprise: a 64×64 texture doesn't fit the PowerVR's texture cache, and the 16×16 one looks the same once it's stretched over a soft splat. The demo now defaults to the 16×16 texture and 2.0σ quads (the texture is rebuilt for each extent, so it still fades to nothing at the quad's edge). Point sampling shows the texels, so it stays off. 320×240 is a held A away.

## In Flycast

The CPU side, as the demo was optimised (plush scene, 15,500 splats, diffuse lighting):

| | CPU per frame |
|---|---|
| First version (C, `fdiv`/`fsqrt`, triangle strips) | 25.0 ms |
| `ftrv` covariance factor, `fsrra`, sprites, 2.5σ quads | 19.0 ms |
| Diffuse lighting, recomputed every frame | 28.6 ms |
| Diffuse lighting, cached (¼ relit per frame) | 21.4 ms |

Flycast's timings come from its CPU emulation, not from real hardware. It doesn't model cache misses or slow instructions, and it doesn't time the graphics chip's fill rate or translucency sorting at all, so use the console numbers above for the PowerVR.
