#!/usr/bin/env python3
"""
Compose dcsplat's ambient background loop (original, procedurally
synthesised) and write it as a 16-bit stereo WAV for wav2adpcm.

    python3 tools/make_music.py --adpcm romdisk/music.adpcm [--wav build/music.wav]
                                [--as-played build/music-as-played.wav] [--seconds 64]

A four-chord cycle in D (Dmaj9, Bm11, Gmaj7#11, Asus2), 16 s per chord with
long crossfades: dark, detuned, band-limited saw pads whose brightness breathes
slowly, a soft sine sub, a few quiet, slow-attack bell tones from D major
pentatonic, and a long convolution reverb. Kept calm and well below full
scale: no sharp attacks, nothing that jumps out, headroom for the codec. Everything is exactly periodic over the loop: each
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
PENTATONIC = [62, 64, 66, 69, 71, 74, 76, 78, 81]  # D major pentatonic, D4..A5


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
    """Soft FM tone: modulator at 2x, a little shimmer, slow 80 ms attack."""
    t = np.arange(n_len) / SR
    index = 0.8 * np.exp(-t / 1.2)
    amp = np.exp(-t / 3.0) * (1 - np.exp(-t / 0.08))
    return amp * np.sin(2 * np.pi * f * t + index * np.sin(2 * np.pi * 2.0 * f * t))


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
    cutoff = 420 + 280 * (0.5 + 0.5 * np.sin(2 * np.pi * t / (cycle / 2)))
    for c, notes in enumerate(CHORDS):
        env = envs[c][:, None]
        for i, m in enumerate(notes):
            level = (0.20, 0.13, 0.11, 0.08, 0.06)[i]        # quieter towards the top
            mix += level * env * pad_note(hz(m), n, rng, cutoff)
        sub = 0.15 * np.sin(2 * np.pi * periodic(hz(notes[0] - 12)) * t)
        mix += env * sub[:, None] * np.array([0.7, 0.7])

    # bells: the same events in every cycle, so the loop repeats exactly
    events = []
    tb = 1.5
    while tb < cycle - 1:
        events.append((tb, rng.choice(PENTATONIC), rng.uniform(0.25, 0.75), rng.uniform(0.025, 0.045)))
        tb += rng.uniform(4.0, 8.0)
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
    loop = 0.5 * mix + 0.8 * wet

    loop -= loop.mean(0)
    loop *= 0.45 / np.abs(loop).max()                      # -7 dBFS peak: headroom
    return loop


def compose_jingle(seconds=6.5):
    """Title-screen chime: a slow, soft bell arpeggio over a Dmaj9 pad that
    swells in and then eases away, with a long reverb tail and a gentle
    cosine fade, so it settles rather than stops. Same palette as the loop."""
    rng = np.random.default_rng(2026)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    mix = np.zeros((n, 2))
    # pad: 0.8 s swell, then a slow cosine ease to nothing by the end
    ease = np.where(t < 2.0, 1.0, 0.5 + 0.5 * np.cos(np.pi * np.clip((t - 2.0) / (seconds - 2.0), 0, 1)))
    env = np.minimum(1, t / 0.8) * ease
    cutoff = 280 + 420 * np.minimum(1, t / 1.5)
    for i, m in enumerate(CHORDS[0]):
        mix += (0.15, 0.09, 0.07, 0.05, 0.04)[i] * env[:, None] * pad_note(hz(m), n, rng, cutoff)
    # unhurried arpeggio, left to right, then a soft answering A5
    notes = [(0.30, 74, 0.25, 0.050), (0.65, 78, 0.38, 0.046), (1.00, 81, 0.50, 0.042),
             (1.35, 85, 0.62, 0.038), (1.70, 86, 0.75, 0.036), (2.50, 81, 0.50, 0.030)]
    blen = int(4.0 * SR)
    for tb, m, pan, lvl in notes:
        s0 = int(tb * SR)
        e = min(n, s0 + blen)
        b = bell(hz(m), blen, rng)[: e - s0] * lvl
        mix[s0:e, 0] += b * np.cos(pan * np.pi / 2)
        mix[s0:e, 1] += b * np.sin(pan * np.pi / 2)
    ir = reverb_ir(3.5, rng, decay=1.3)
    size = 1 << int(np.ceil(np.log2(n + len(ir))))
    wet = np.zeros_like(mix)
    for ch in range(2):
        spec = np.fft.rfft(mix[:, ch], size) * np.fft.rfft(ir[:, ch], size)
        wet[:, ch] = np.fft.irfft(spec, size)[:n]
    out = 0.5 * mix + 0.8 * wet
    # the last 2.5 s settle away on a cosine, to true silence at the end
    tail = np.clip((t - (seconds - 2.5)) / 2.5, 0, 1)
    out *= (0.5 + 0.5 * np.cos(np.pi * tail))[:, None]
    out -= out.mean(0)
    out *= (0.5 + 0.5 * np.cos(np.pi * tail))[:, None]      # keep the end at exactly zero after DC removal
    return out * (0.38 / np.abs(out).max())


def resample(x, sr_in, sr_out):
    """Band-limited resampling by FFT (x: samples x channels)."""
    n_out = int(round(len(x) * sr_out / sr_in))
    spec = np.fft.rfft(x, axis=0)
    out = np.zeros((n_out // 2 + 1, x.shape[1]), complex)
    m = min(len(spec), len(out))
    out[:m] = spec[:m]
    return np.fft.irfft(out, n_out, axis=0) * (n_out / len(x))


def write_wav(path, loop, rate=None):
    pcm = np.clip(np.rint(loop * 32767), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate or SR)
        w.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adpcm", help="AICA ADPCM output: left channel, then right")
    ap.add_argument("--wav", help="16-bit WAV of the loop as composed")
    ap.add_argument("--as-played", help="16-bit WAV of the ADPCM decoded, as the AICA plays it")
    ap.add_argument("--leak", action="store_true",
                    help="encode for a leaky decoder (x254/256 per sample), see aica_adpcm.py")
    ap.add_argument("--seconds", type=float, default=64.0)
    ap.add_argument("--jingle", help="title jingle as AICA ADPCM, 22.05 kHz, left then right")
    ap.add_argument("--jingle-wav", help="16-bit WAV of the jingle")
    args = ap.parse_args()
    if args.jingle or args.jingle_wav:
        import aica_adpcm as ad
        j = compose_jingle()
        if args.jingle_wav:
            write_wav(args.jingle_wav, j)
        pcm = np.clip(np.rint(j * 32767), -32768, 32767).astype(np.int16)
        if args.jingle:
            with open(args.jingle, "wb") as f:
                for ch in range(2):
                    codes, _, _ = ad.encode(pcm[:, ch], leak=args.leak)   # from the reset state
                    b = ad.pack(codes).tobytes()
                    # Each channel a whole number of 32-byte blocks, so the
                    # right channel starts aligned: the player copies 4 bytes
                    # at a time, and an unaligned read crashes a real SH-4.
                    # 0x80 bytes (codes 0 and 8 alternating) are ADPCM silence.
                    f.write(b + b"\x80" * (-len(b) % 32))
        print(f"jingle: {len(pcm) / SR:.2f} s, {len(pcm)} samples")
        if not (args.adpcm or args.wav or args.as_played):
            return
    loop = compose(args.seconds)
    pcm = np.clip(np.rint(loop * 32767), -32768, 32767).astype(np.int16)
    print(f"composed {len(loop) / SR:.1f} s: peak {np.abs(loop).max():.2f}, "
          f"rms {np.sqrt((loop ** 2).mean()):.3f}", flush=True)
    if args.wav:
        write_wav(args.wav, loop)
    if args.adpcm or args.as_played:
        import aica_adpcm as ad
        chans, played = [], []
        for ch in range(2):
            codes, start, end = ad.encode_loop(pcm[:, ch], leak=args.leak)
            assert start == end or abs(start[0] - end[0]) < 64, (start, end)
            chans.append(ad.pack(codes))
            # play it as the AICA would: twice through, from the loop's own start state
            dec, _, _ = ad.decode(np.concatenate([codes, codes]), *start, leak=args.leak)
            played.append(dec)
            err = dec[: len(codes)].astype(float) - pcm[:, ch]
            seam = np.abs(np.diff(dec[len(codes) - 4: len(codes) + 4].astype(float))).max()
            print(f"  channel {ch}: ADPCM SNR "
                  f"{10 * np.log10((pcm[:, ch].astype(float) ** 2).mean() / (err ** 2).mean()):.1f} dB, "
                  f"state at loop start {start}, end {end}, largest step across the seam {seam:.0f}",
                  flush=True)
        if args.adpcm:
            with open(args.adpcm, "wb") as f:
                f.write(chans[0].tobytes())
                f.write(chans[1].tobytes())
            print(f"wrote {args.adpcm}")
        if args.as_played:
            both = np.stack(played, 1).astype(float) / 32767
            write_wav(args.as_played, both)
            print(f"wrote {args.as_played} (two passes of the loop)")


if __name__ == "__main__":
    main()
