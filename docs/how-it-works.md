# How it works

[← Back to the README](../README.md)

## Offline: `tools/`

1. **Import.** [`make_scene.py`](../tools/make_scene.py) reads a standard 3D Gaussian Splatting `.ply` or an antimatter15-style `.splat` file, or builds a procedural scene (`--procedural`: the splat garden, or the jellyfish, fireworks and aurora in [`procedural_scenes.py`](../tools/procedural_scenes.py), whose parts carry weights saying which matter most at low detail).
2. **Level and frame.** `--auto-level` finds the floor or table the capture sits on (RANSAC, using only planes with the whole scene on one side), turns it level, and centres the subject.
3. **Choose the 16,000 splats that matter.** Splats are ranked by opacity × screen area and the most important are kept. `--keep-radius` crops the background away from the subject first. Scenes in a glass case drop the few stray "floaters" outside the case.
4. **Factor each covariance.** Each splat's 3×3 covariance Σ is stored as a factor M with Σ = M·Mᵀ (its axes scaled by their standard deviations). The spare fourth float of each column holds a lighting normal: the splat's shortest axis, scaled by how flat it is.
5. **Write `.gsp`.** A 96-byte header (title, default camera, bounds, flags) plus 64 bytes per splat, which is two SH-4 cache lines.

## Per frame, on the SH-4: `src/main.c`

The projection, screen centre and camera orbit are composed once per frame in the SH-4's back bank of registers (XMTRX), with [SH4ZAM](https://github.com/gyrovorbis/sh4zam), and stay there for the splats and the polygons. By default the CPU then bucket-sorts the splats by depth, one `fipr` each, and draws them far to near. For each splat:

1. Transform the centre with one `ftrv`, divide by depth to get its screen position, and skip it if it's behind the camera or off screen.
2. Take M's three columns through the same matrix (three more `ftrv`), subtract the screen position times each one's depth, which leaves the perspective Jacobian's result, and sum the result into the 2D screen covariance (EWA splatting), plus a small low-pass term.
3. Take the 2×2 covariance's Cholesky factor to get the parallelogram's two half-axes. The Gaussian texture is round, so any factor of the covariance draws the same ellipse, and this one needs no eigenvectors. Square roots are `x · fsrra(x)`.
4. Emit one sprite: a parallelogram 2.0σ in each direction, textured with a Gaussian falloff and tinted with the splat's colour and opacity, and send it to the Tile Accelerator through the store queues.

The PowerVR does the rest, including all the sorting if you switch to autosort (hold Start).

## On top of the splats

- **Lighting (Y cycles the modes):**

  | Mode | How it works |
  |---|---|
  | Baked | The captured colours, unchanged |
  | Fog headlamp | The PowerVR's table fog, at no CPU cost |
  | Point glow | Additive glow from the light, added to each splat's colour |
  | Diffuse | The scene dimmed, then each splat lit by its normal and distance from the light |
  | Diffuse + fog | Both together |

  Diffuse lighting and point glow depend only on the light, so they're cached and a quarter of the splats are relit each frame. That cut diffuse's cost from +9 ms to about +2.7 ms.
- **Display case:** about 170 small glass polygons with a Fresnel-style edge fade and metal edges, all in the translucent list so they sort against the splats.
- **Plinth:** a chamfered octagonal prism of procedural marble, using the PowerVR2's **hardware bump mapping**. A bump pass encodes the light direction per vertex in the offset colour, then a colour pass multiplies the marble on top.
- **Plaques:** two raised brass plaques, front and back, engraved with the scene's title. Their texture and bump map are generated at scene load.
- **Scan-line transitions:** the old scene dissolves top-down under a glowing scan plane, the next one loads while the screen is empty, then it builds up again from the bottom. The splat loop is compiled with and without the scan test, so normal frames pay nothing for it.
- **Title jingle:** a 6.5-second chime in the same style as the music: a slow, soft bell arpeggio over a Dmaj9 swell that eases away into its reverb. It plays once as the title appears, through the same ADPCM stream as the music: the stream plays the jingle, then near-silence, then switches to the loop. A separate one-shot sound-effect voice slowed Flycast to a crawl.
- **Ambient music:** an original 64-second loop, composed and synthesised by [`tools/make_music.py`](../tools/make_music.py): a four-chord cycle in D with detuned pads, FM bells and reverb. Every oscillator is rounded to a whole number of cycles per loop and the reverb is a circular convolution, so the loop is seamless. It's encoded to AICA 4-bit ADPCM (1.4 MB) by [`tools/aica_adpcm.py`](../tools/aica_adpcm.py). That's a closed-loop encoder matched to the hardware decoder, which reaches about 45 dB of signal-to-noise. It encodes the loop twice in a row and keeps the second pass, so the decoder's state at the loop start equals its state at the end, and the wrap can't glitch. The sound chip streams it. One AICA voice can only loop about 3 seconds, so the SH-4 refills a small sound-RAM buffer straight from the romdisk, at about 22 KB/s.
- **Camera director:** five shots (wide orbit, push in, crane up, low sweep, pull back), eased together with a slight handheld sway. Rooms keep the camera inside the walls, and cases keep it outside the glass.
