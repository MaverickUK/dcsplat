#!/usr/bin/env python3
"""
Bake every scene in tools/scenes.json into romdisk/NN-<id>.gsp, in list order,
with its title and default camera in the header. The demo cycles through them
with D-pad left/right.

    python3 tools/bake_scenes.py [--only id,id] [--max 16000]
"""
import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CAPTURES = os.environ.get("DCSPLAT_CAPTURES", os.path.join(ROOT, "captures"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--max", type=int, default=16000)
    ap.add_argument("--out", default=os.path.join(ROOT, "romdisk"))
    args = ap.parse_args()

    scenes = list(enumerate(json.load(open(os.path.join(HERE, "scenes.json")))["scenes"]))
    os.makedirs(args.out, exist_ok=True)
    if args.only:                         # just these, keeping their numbers and the rest
        keep = args.only.split(",")
        scenes = [(i, s) for i, s in scenes if s["id"] in keep]
    else:
        for old in glob.glob(os.path.join(args.out, "*.gsp")):
            os.remove(old)

    for i, s in scenes:
        src = s["source"] and os.path.join(CAPTURES, s["source"])
        if src and not os.path.exists(src):
            sys.exit(f"missing capture {src}: run tools/fetch_captures.py first")
        c = s["camera"]
        out = os.path.join(args.out, f"{i:02d}-{s['id']}.gsp")
        cmd = [sys.executable, os.path.join(HERE, "make_scene.py"), "-o", out, "-n", str(args.max),
               "--title", s["title"], "--camera", f"{c['az']},{c['el']},{c['dist']},{c['ty']}"] + s["args"]
        if src:
            cmd += ["--splat", src]
        if s.get("case"):
            cmd += ["--case"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        print(f"{os.path.basename(out):24s} {os.path.getsize(out) / 1e6:5.2f} MB  {s['title']}")


if __name__ == "__main__":
    main()
