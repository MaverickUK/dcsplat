#!/usr/bin/env python3
"""
Compose dcsplat's ambient background loop (original, procedurally
synthesised) and write it as a 16-bit stereo WAV for wav2adpcm.

    python3 tools/make_music.py romdisk/music.wav [--seconds 64]

A four-chord cycle in D (Dmaj9, Bm11, Gmaj7#11, Asus2), 16 s per chord with
long crossfades: detuned, band-limited saw pads whose brightness breathes
slowly, a soft sine sub, sparse FM bells from D major pentatonic, and a long
convolution reverb. Everything is exactly periodic over the loop: each
oscillator's frequency is rounded (by at most 1/(2 * loop) Hz) to a whole
number of cycles per loop, bells wrap around the end, and the reverb is a
circular convolution, i.e. the steady state of the looping signal. So the
loop is seamless by construction.
"""
import argparse
import wave

import numpy as np

SR = 22050

CHORDS = [  # MIDI notes
    [50, 57, 66, 73, 76],   # Dmaj9
    [47, 54, 62, 69, 76],   # Bm11
    [43, 50, 59, 66, 73],   # Gmaj7#11
    [45, 52, 59, 64, 69],   # Asus2
]
PENTATONIC = [74, 76, 78, 81, 83, 86, 88, 90, 93]  # D major pentatonic, D5..A6


LOOP = 64.0


def periodic(f):
    """Round f to a whole number of cycles per loop."""
    return round(f * LOOP) / LOOP


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def chord_envelopes(n, cycle, chord_len, fade):
    """Per chord, a periodic gain envelope: on for chord_len with raised-cosine
    fades of `fade` seconds centred on the boundaries."""
    t = np.arange(n) / SR
    envs = []
    for c in range(len(CHORDS)):
        start = c * chord_len
        ph = (t - start) % cycle
        g = np.zeros(n)
        g[ph < chord_len] = 1.0
        rise = ph < fade / 2                               # first half of the incoming fade
        g[rise] = 0.5 + 0.5 * np.sin(np.pi * ph[rise] / fade)
        fall_in = (ph >= cycle - fade / 2)                 # second half before we start
        g[fall_in] = 0.5 - 0.5 * np.sin(np.pi * (cycle - ph[fall_in]) / fade)
        tail = (ph >= chord_len - fade / 2) & (ph < chord_len + fade / 2)
        g[tail] = 0.5 - 0.5 * np.sin(np.pi * (ph[tail] - chord_len) / fade)
        envs.append(g)
    return envs


def pad_note(f, n, rng, cutoff):
    """Three detuned band-limited saws, panned L / C / R. cutoff: per-sample Hz."""
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for detune, pan in ((-7, 0.15), (0, 0.5), (7, 0.85)):
        fd = periodic(f * 2 ** (detune / 1200))
        phase = rng.uniform(0, 2 * np.pi)
        voice = np.zeros(n)
        k = 1
        while fd * k < 7000:
            # soft 4th-order roll-off above the breathing cutoff
            g = 1.0 / (1.0 + (fd * k / cutoff) ** 4)
            voice += g / k * np.sin(2 * np.pi * fd * k * t + phase * k)
            k += 1
        out[:, 0] += voice * np.cos(pan * np.pi / 2)
        out[:, 1] += voice * np.sin(pan * np.pi / 2)
    return out


def bell(f, n_len, rng):
    """FM bell: modulator at 3.5x, index and amplitude decaying."""
    t = np.arange(n_len) / SR
    index = 2.2 * np.exp(-t / 0.6)
    amp = np.exp(-t / 2.4) * (1 - np.exp(-t / 0.004))
    return amp * np.sin(2 * np.pi * f * t + index * np.sin(2 * np.pi * 3.5 * f * t))


def reverb_ir(seconds, rng, decay):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    for ch in range(2):
        noise = rng.standard_normal(n)
        # darken the tail: one-pole low-pass via cumulative smoothing
        smooth = np.convolve(noise, np.ones(6) / 6, mode="same")
        ir[:, ch] = smooth * np.exp(-t / decay)
    ir[: int(0.012 * SR)] = 0                              # pre-delay
    return ir / np.sqrt((ir ** 2).sum(0))


def compose(seconds):
    global LOOP
    LOOP = float(seconds)
    rng = np.random.default_rng(1998)
    cycle = LOOP
    chord_len = cycle / len(CHORDS)
    n = int(cycle * SR)
    t = np.arange(n) / SR

    mix = np.zeros((n, 2))
    envs = chord_envelopes(n, cycle, chord_len, fade=6.0)
    # brightness breathes with a period that divides the loop
    cutoff = 700 + 500 * (0.5 + 0.5 * np.sin(2 * np.pi * t / (cycle / 2)))
    for c, notes in enumerate(CHORDS):
        env = envs[c][:, None]
        for i, m in enumerate(notes):
            level = 0.20 if i == 0 else 0.13
            mix += level * env * pad_note(hz(m), n, rng, cutoff)
        sub = 0.22 * np.sin(2 * np.pi * periodic(hz(notes[0] - 12)) * t)
        mix += env * sub[:, None] * np.array([0.7, 0.7])

    # bells: the same events in every cycle, so the loop repeats exactly
    events = []
    tb = 1.5
    while tb < cycle - 1:
        events.append((tb, rng.choice(PENTATONIC), rng.uniform(0.2, 0.8), rng.uniform(0.05, 0.11)))
        tb += rng.uniform(2.0, 4.5)
    blen = int(6 * SR)
    for tb, m, pan, lvl in events:
        idx = (int(tb * SR) + np.arange(blen)) % n         # tails wrap to the start
        b = bell(hz(m), blen, rng) * lvl
        np.add.at(mix[:, 0], idx, b * np.cos(pan * np.pi / 2))
        np.add.at(mix[:, 1], idx, b * np.sin(pan * np.pi / 2))

    # long reverb as a circular convolution: the steady state of the loop
    ir = reverb_ir(4.0, rng, decay=1.3)
    wet = np.zeros_like(mix)
    for ch in range(2):
        spec = np.fft.rfft(mix[:, ch], n) * np.fft.rfft(ir[:, ch], n)
        wet[:, ch] = np.fft.irfft(spec, n)
    loop = 0.55 * mix + 0.75 * wet

    loop -= loop.mean(0)
    loop *= 0.70 / np.abs(loop).max()                      # -3 dBFS peak
    return loop


def write_wav(path, loop):
    pcm = np.clip(np.rint(loop * 32767), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=64.0)
    args = ap.parse_args()
    loop = compose(args.seconds)
    write_wav(args.out, loop)
    # compare the step across the seam with the typical sample-to-sample step
    seam = np.abs(loop[0] - loop[-1]).max()
    typical = np.abs(np.diff(loop, axis=0)).max()
    print(f"wrote {args.out}: {len(loop) / SR:.1f} s, peak {np.abs(loop).max():.2f}, "
          f"rms {np.sqrt((loop ** 2).mean()):.3f}, seam step {seam:.4f} "
          f"(largest step inside the loop {typical:.4f})")


if __name__ == "__main__":
    main()
