#!/usr/bin/env python3
"""
AICA (Yamaha) 4-bit ADPCM, encoder and decoder.

The decoder follows the AICA hardware as Flycast emulates it (sgc_if.cpp
DecodeADPCM): no leak. The encoder is closed-loop against that decoder: for
each sample it tries the nearest codes and keeps whichever lands closest,
given the decoder's real state, so errors don't accumulate.

For a seamless streamed loop the decoder state must be the same at the loop's
start as at its end, so encode_loop() encodes the loop twice in a row and
keeps the second pass, whose starting state is the first pass's end state.

Low nibble first (sample 0 in bits 0-3), as the AICA reads it.

leak=True models a decoder that multiplies its running value by 254/256
before each sample (truncating towards zero), as KallistiOS's reference
decoder in wav2adpcm does. Flycast's AICA doesn't; which one matches the
real chip is an open question, so the demo carries both encodings.
"""
import numpy as np

QS = (0x0e6, 0x0e6, 0x0e6, 0x0e6, 0x133, 0x199, 0x200, 0x266)   # step multipliers, x.8
SCALE = (1, 3, 5, 7, 9, 11, 13, 15)                              # (2n + 1), x.3


def _step(code, prev, quant):
    sign = -1 if code & 8 else 1
    data = code & 7
    rv = min((quant * SCALE[data]) >> 3, 0x7FFF)
    rv = max(-32768, min(32767, sign * rv + prev))
    quant = max(127, min(24576, (quant * QS[data]) >> 8))
    return rv, quant


def _leak(prev):
    return int(prev * 254 / 256)          # C integer division: towards zero


def encode(pcm, prev=0, quant=127, leak=False):
    """pcm: int16 array. Returns (codes uint8 array of nibbles, prev, quant)."""
    codes = np.empty(len(pcm), np.uint8)
    pcm = pcm.astype(np.int64).tolist()
    for i, target in enumerate(pcm):
        if leak:
            prev = _leak(prev)
        diff = target - prev
        # ideal magnitude index: |diff| ~ (2n + 1) * quant / 8
        n = int(abs(diff) * 8 / quant)
        n = min(7, (n - 1) // 2 if n > 0 else 0)
        sign = 8 if diff < 0 else 0
        best = None
        for d in (n - 1, n, n + 1):
            if 0 <= d <= 7:
                v, q = _step(sign | d, prev, quant)
                e = abs(target - v)
                if best is None or e < best[0]:
                    best = (e, sign | d, v, q)
        _, code, prev, quant = best
        codes[i] = code
    return codes, prev, quant


def decode(codes, prev=0, quant=127, leak=False):
    out = np.empty(len(codes), np.int16)
    for i, c in enumerate(codes.tolist()):
        if leak:
            prev = _leak(prev)
        prev, quant = _step(c, prev, quant)
        out[i] = prev
    return out, prev, quant


def pack(codes):
    """Two nibbles per byte, low nibble first."""
    if len(codes) % 2:
        codes = np.append(codes, 0)
    return (codes[0::2] | (codes[1::2] << 4)).astype(np.uint8)


def encode_loop(pcm, leak=False):
    """Encode a loop so that the decoder state is continuous across the
    wrap: run it twice and keep the second pass."""
    _, prev, quant = encode(pcm, leak=leak)
    codes, prev2, quant2 = encode(pcm, prev, quant, leak=leak)
    return codes, (prev, quant), (prev2, quant2)
