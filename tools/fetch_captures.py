#!/usr/bin/env python3
"""
Download the Gaussian splat captures that tools/scenes.json uses into
captures/ (or $DCSPLAT_CAPTURES). Already-downloaded files are skipped.

The captures are third-party data under their own licences (mostly
non-commercial research licences); see the README before redistributing
anything built from them.
"""
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def captures_dir():
    return os.environ.get("DCSPLAT_CAPTURES", os.path.join(ROOT, "captures"))


def main():
    out = captures_dir()
    os.makedirs(out, exist_ok=True)
    scenes = json.load(open(os.path.join(HERE, "scenes.json")))["scenes"]
    seen = set()
    for s in scenes:
        if not s.get("source") or s["source"] in seen:
            continue
        seen.add(s["source"])
        path = os.path.join(out, s["source"])
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"have  {s['source']}")
            continue
        print(f"fetch {s['source']}  <- {s['url']}", flush=True)
        tmp = path + ".part"
        with urllib.request.urlopen(s["url"]) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        os.replace(tmp, path)
    print(f"captures in {out}")


if __name__ == "__main__":
    sys.exit(main())
