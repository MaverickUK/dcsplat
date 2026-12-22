#!/usr/bin/env python3
"""
Decode the screenshots that a -DDCSPLAT_SHOTS build prints over the serial
console (base64 RGB888 or RGB565 frames between "SHOT name w h" and "ENDSHOT") into PNGs.

    python3 tools/grab_shots.py flycast.log docs/screenshots
"""
import base64
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preview import write_png  # noqa: E402


def main():
    log, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    name, w, h, chunks = None, 0, 0, []
    for raw in open(log, "rb"):
        line = raw.decode("ascii", "replace").strip()
        if line.startswith("SHOT "):
            _, name, w, h = line.split()
            w, h, chunks = int(w), int(h), []
        elif line.startswith("~") and name:
            chunks.append(line[1:])
        elif line == "ENDSHOT" and name:
            data = base64.b64decode("".join(chunks))
            if len(data) >= w * h * 3:
                img = np.frombuffer(data[: w * h * 3], np.uint8).reshape(h, w, 3)[:, :, ::-1]
            else:
                px = np.frombuffer(data[: w * h * 2], "<u2").reshape(h, w).astype(np.uint32)
                r = ((px >> 11) & 31) * 255 // 31
                g = ((px >> 5) & 63) * 255 // 63
                b = (px & 31) * 255 // 31
                img = np.stack([r, g, b], 2).astype(np.uint8)
            path = os.path.join(outdir, f"{name}.png")
            write_png(path, img)
            print(f"{path}  mean brightness {img.mean():.0f}")
            name = None


if __name__ == "__main__":
    main()
