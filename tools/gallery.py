#!/usr/bin/env python3
"""
Bake every scene in tools/scenes.json and render gallery images + PowerVR load
statistics with the reference renderer (tools/preview.py).

    python3 tools/gallery.py OUTDIR [--only id,id] [--jobs 4]

Writes OUTDIR/<id>.gsp, OUTDIR/<id>-hero.png, OUTDIR/<id>-v1.png, -v2.png
(half size) and OUTDIR/data.json.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preview as P  # noqa: E402

CAPTURES = os.environ.get("DCSPLAT_CAPTURES", os.path.join(os.path.dirname(HERE), "captures"))


def bake(scene, out):
    cmd = [sys.executable, os.path.join(HERE, "make_scene.py"), "-o", out] + scene["args"]
    if scene["source"]:
        cmd += ["--splat", os.path.join(CAPTURES, scene["source"])]
    subprocess.run(cmd, check=True, capture_output=True)


def do_scene(scene, outdir):
    gsp = os.path.join(outdir, scene["id"] + ".gsp")
    bake(scene, gsp)
    rec = P.load(gsp)
    cam = scene["camera"]
    views = []
    for k, daz in enumerate([0.0, 2.1, 4.2]):
        img, st = P.render(rec, cam["az"] + daz, cam["el"], cam["dist"], ty=cam["ty"])
        name = f"{scene['id']}-hero.png" if k == 0 else f"{scene['id']}-v{k}.png"
        P.write_png(os.path.join(outdir, name), img if k == 0 else img[::2, ::2].copy())
        st["image"] = name
        views.append(st)
    result = {"id": scene["id"], "count": int(len(rec)), "views": views}
    if scene.get("ladder"):
        result["ladder"] = []
        for n in scene["ladder"]:
            img, st = P.render(rec, cam["az"], cam["el"], cam["dist"], ty=cam["ty"], count=n)
            name = f"{scene['id']}-n{n}.png"
            P.write_png(os.path.join(outdir, name), img[::2, ::2].copy())
            st.update(image=name, count=n)
            result["ladder"].append(st)
    print(f"{scene['id']}: done", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    scenes = json.load(open(os.path.join(HERE, "scenes.json")))["scenes"]
    if args.only:
        keep = set(args.only.split(","))
        scenes = [s for s in scenes if s["id"] in keep]
    for s in scenes:
        if s["id"] == "living-room":
            s["ladder"] = [2000, 4000, 8000, 16000]
    with ProcessPoolExecutor(args.jobs) as ex:
        results = list(ex.map(do_scene, scenes, [args.outdir] * len(scenes)))
    path = os.path.join(args.outdir, "data.json")
    old = json.load(open(path)) if os.path.exists(path) and args.only else {}
    data = {r["id"]: r for r in old.get("results", [])}
    data.update({r["id"]: r for r in results})
    json.dump({"results": list(data.values())}, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
