#!/usr/bin/env python3
"""
The dcsplat logo: three overlapping translucent ellipses ("sorted ellipses",
a nod to the PowerVR's per-pixel translucency sorting) and a lowercase
geometric "dcsplat" wordmark built from circles, arcs and round-capped strokes.

    python3 tools/make_logo.py --texture romdisk/logo.tex   # demo wordmark, 512x128 ARGB4444
    python3 tools/make_logo.py --banner docs/logo.png       # README banner
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preview import write_png  # noqa: E402

STROKE = 0.2          # stroke width, in x-heights
GAP = 0.2             # space between letters

# The three ellipses, in a 120x120 design box: centre, radii, rotation, colour.
ELLIPSES = [
    ((48, 62), (34, 18), -35, (255, 77, 109)),
    ((70, 56), (34, 18), 35, (46, 196, 241)),
    ((60, 76), (38, 14), 0, (255, 200, 61)),
]
ELLIPSE_ALPHA = 0.75


def _ring(x, y, cx, cy, r, a0=None, a1=None):
    """Points on a ring of radius r (centre line), optionally only between
    angles a0..a1 (degrees, counter-clockwise from +x, y up), round caps."""
    d = np.hypot(x - cx, y - cy)
    on = np.abs(d - r) <= STROKE / 2
    if a0 is not None:
        ang = (np.degrees(np.arctan2(y - cy, x - cx)) - a0) % 360
        on &= ang <= (a1 - a0) % 360
        for a in (a0, a1):
            ex, ey = cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))
            on |= np.hypot(x - ex, y - ey) <= STROKE / 2
    return on


def _line(x, y, x0, y0, x1, y1):
    """Round-capped stroke from (x0, y0) to (x1, y1)."""
    dx, dy = x1 - x0, y1 - y0
    t = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(x - (x0 + t * dx), y - (y0 + t * dy)) <= STROKE / 2


R = 0.5 - STROKE / 2  # bowl radius (centre line), so a bowl spans 0..1 in x-height
RS = (1 - STROKE) / 4  # radius of each half of the s


def _letters():
    """Each letter: (advance width, function(x, y) -> bool mask); x-height 1."""
    h = STROKE / 2
    return [
        (1.0, lambda x, y: _ring(x, y, 0.5, 0.5, R) | _line(x, y, 1 - h, h, 1 - h, 1.45)),            # d
        (0.95, lambda x, y: _ring(x, y, 0.5, 0.5, R, 40, 320)),                                         # c
        # s: two stacked arcs of radius (1 - stroke) / 4 that meet at mid-height
        (0.62, lambda x, y: _ring(x, y, 0.31, 1 - h - RS, RS, 25, 270)
                            | _ring(x, y, 0.31, h + RS, RS, 205, 90)),                                 # s
        (1.0, lambda x, y: _ring(x, y, 0.5, 0.5, R) | _line(x, y, h, -0.45, h, 1 - h)),               # p
        (0.2, lambda x, y: _line(x, y, h, h, h, 1.45)),                                                 # l
        (1.0, lambda x, y: _ring(x, y, 0.5, 0.5, R) | _line(x, y, 1 - h, h, 1 - h, 1 - h)),           # a
        (0.62, lambda x, y: _line(x, y, 0.22, h, 0.22, 1.3) | _line(x, y, h, 1 - h, 0.62 - h, 1 - h)),  # t
    ]


def wordmark(width, height, ss=4):
    """Anti-aliased coverage (0..1) of "dcsplat", fitted into width x height."""
    letters = _letters()
    total = sum(w for w, _ in letters) + GAP * (len(letters) - 1)
    # vertical extent: descender -0.45 .. ascender 1.45
    scale = min((width * 0.94) / total, (height * 0.94) / 1.9)
    ox = (width - total * scale) / 2
    oy = (height - 1.9 * scale) / 2 + 1.45 * scale     # pixel row of the baseline... flipped below
    ys, xs = np.mgrid[0:height * ss, 0:width * ss]
    px = (xs + 0.5) / ss
    py = (ys + 0.5) / ss
    gx = (px - ox) / scale
    gy = (oy - py) / scale                              # y up
    cov = np.zeros(px.shape, bool)
    x0 = 0.0
    for w, f in letters:
        cov |= f(gx - x0, gy)
        x0 += w + GAP
    return cov.reshape(height, ss, width, ss).mean(axis=(1, 3))


def ellipses(width, height, box, ox, oy, ss=4):
    """RGBA layers (premultiplied over transparent) of the three ellipses,
    drawn in order, inside a box x box square at (ox, oy)."""
    ys, xs = np.mgrid[0:height * ss, 0:width * ss]
    px = ((xs + 0.5) / ss - ox) / box * 120
    py = ((ys + 0.5) / ss - oy) / box * 120
    rgb = np.zeros((height * ss, width * ss, 3))
    a = np.zeros((height * ss, width * ss))
    for (cx, cy), (rx, ry), rot, col in ELLIPSES:
        t = math.radians(rot)
        dx, dy = px - cx, py - cy
        u = dx * math.cos(t) + dy * math.sin(t)
        v = -dx * math.sin(t) + dy * math.cos(t)
        inside = (u / rx) ** 2 + (v / ry) ** 2 <= 1
        k = inside * ELLIPSE_ALPHA
        rgb = rgb * (1 - k[..., None]) + np.array(col) / 255 * k[..., None]
        a = a + k * (1 - a)
    rgb = rgb.reshape(height, ss, width, ss, 3).mean(axis=(1, 3))
    a = a.reshape(height, ss, width, ss).mean(axis=(1, 3))
    return rgb, a


def banner(path, width=1280, height=400):
    bg = np.array([13, 15, 23]) / 255
    img = np.ones((height, width, 3)) * bg
    box = height * 0.78
    rgb, a = ellipses(width, height, box, width * 0.07, (height - box) / 2)
    img = img * (1 - a[..., None]) + rgb
    word = wordmark(int(width * 0.62), int(height * 0.6))
    wy, wx = (height - word.shape[0]) // 2 + int(height * 0.04), int(width * 0.34)
    region = img[wy:wy + word.shape[0], wx:wx + word.shape[1]]
    img[wy:wy + word.shape[0], wx:wx + word.shape[1]] = region * (1 - word[..., None]) + word[..., None]
    write_png(path, (np.clip(img, 0, 1) * 255).astype(np.uint8))


def texture(path, width=512, height=128):
    """White wordmark, coverage in alpha, as raw little-endian ARGB4444."""
    a4 = np.rint(wordmark(width, height) * 15).astype(np.uint16)
    (a4 << 12 | 0x0fff).astype("<u2").tofile(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banner")
    ap.add_argument("--texture")
    args = ap.parse_args()
    if args.banner:
        os.makedirs(os.path.dirname(args.banner) or ".", exist_ok=True)
        banner(args.banner)
        print(f"wrote {args.banner}")
    if args.texture:
        texture(args.texture)
        print(f"wrote {args.texture}")


if __name__ == "__main__":
    main()
