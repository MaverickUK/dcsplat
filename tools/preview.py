#!/usr/bin/env python3
"""
Reference renderer for .gsp scenes, mirroring render_splats() in src/main.c
line for line (same camera, projection, eigen-decomposition and quad
construction), but blending with an explicit back-to-front sort instead of
the PowerVR's hardware autosort. Use it to check a scene before building.

    python3 tools/preview.py romdisk/scene.gsp -o preview.png --az 0.6
"""
import argparse
import struct
import zlib

import numpy as np

W, H = 640, 480
FOCAL = 554.0
CAM_TY = 1.3
SIGMA_K = 2.5


def load(path):
    with open(path, "rb") as f:
        magic, ver, n = struct.unpack("<4sII", f.read(12))
        assert magic == b"DCGS" and ver == 4
        f.read(84)  # camera, bounds, flags, title
        rec = np.frombuffer(f.read(n * 64), dtype=[("pos", "<f4", 3), ("argb", "<u4"), ("m", "<f4", (3, 4))])
    return rec


def write_png(path, img):
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(chunk(b"IEND", b""))


LIGHT_MODES = ["baked", "fog", "glow", "diffuse", "diffuse+fog"]


def light_setup(d0, ty0, t):
    """Light position and range at time t, as light_update() in main.c."""
    R = 0.45 * d0
    pos = np.array([R * np.cos(t * 0.6), ty0 + R * (0.1 + 0.35 * np.sin(t * 1.1)), 0.85 * R * np.sin(t * 0.6)])
    return pos, (0.6 * d0) ** 2


def render(rec, az, el, dist, size=1.0, count=None, ty=CAM_TY, light=None):
    """Render like the Dreamcast would. Returns (image, stats); stats describe
    the load on the PowerVR (fill, per-tile primitive counts).
    light: None or dict(mode=one of LIGHT_MODES, d0=scene default distance,
    t=animation time), mirroring the light modes in main.c."""
    ce, se, ca, sa = np.cos(el), np.sin(el), np.cos(az), np.sin(az)
    eye = np.array([dist * ce * sa, ty + dist * se, dist * ce * ca])
    f = np.array([-ce * sa, -se, -ce * ca])
    r = np.array([-f[2], 0.0, f[0]]); r /= np.linalg.norm(r)
    u = np.cross(r, f)

    rec = rec[:count] if count else rec
    d = rec["pos"].astype(np.float64) - eye
    zc, xc, yc = d @ f, d @ r, d @ u
    ok = zc > 0.25
    iz = np.where(ok, 1 / np.where(ok, zc, 1), 0)
    sx, sy = W / 2 + FOCAL * xc * iz, H / 2 - FOCAL * yc * iz

    fiz = FOCAL * iz
    px, py = xc * iz, yc * iz
    t0 = fiz[:, None] * (r[None] - px[:, None] * f[None])
    t1 = fiz[:, None] * (py[:, None] * f[None] - u[None])
    Mt = rec["m"][:, :, :3].astype(np.float64)  # rows = columns of M
    S = np.transpose(Mt, (0, 2, 1)) @ Mt
    uu = np.einsum("nij,nj->ni", S, t0)
    vv = np.einsum("nij,nj->ni", S, t1)
    A = (t0 * uu).sum(1) + 0.3
    B = (t1 * uu).sum(1)
    C = (t1 * vv).sum(1) + 0.3
    mid, hd = 0.5 * (A + C), 0.5 * (A - C)
    rr = np.sqrt(hd * hd + B * B)
    l1, l2 = mid + rr, np.maximum(mid - rr, 0.1)
    k = SIGMA_K * size
    r1, r2 = k * np.sqrt(l1), k * np.sqrt(l2)
    vx, vy = B, l1 - A
    ln = np.sqrt(vx * vx + vy * vy)
    deg = ln < 1e-6
    vx = np.where(deg, 1.0, vx / np.where(deg, 1, ln))
    vy = np.where(deg, 0.0, vy / np.where(deg, 1, ln))
    ok &= r1 <= 220

    argb = rec["argb"]
    col = np.stack([(argb >> 16) & 255, (argb >> 8) & 255, argb & 255], 1) / 255.0
    alpha = (argb >> 24) / 255.0
    bg = np.array([0.02, 0.02, 0.05])
    marker = None
    if light and light["mode"] != "baked":
        mode, d0 = light["mode"], light["d0"]
        lpos, lr2 = light_setup(d0, ty, light.get("t", 0.0))
        L = lpos[None] - rec["pos"].astype(np.float64)
        d2 = (L * L).sum(1) + 1e-4
        atten = lr2 / (lr2 + d2)
        if mode == "glow":
            col = np.clip(col + (atten ** 3 * 190 / 255)[:, None] * np.array([1.0, 210 / 256, 140 / 256]), 0, 1)
        elif mode.startswith("diffuse"):
            n = rec["m"][:, :, 3].astype(np.float64)
            fl = np.linalg.norm(n, axis=1)
            ndl = np.abs((n * L).sum(1)) / np.sqrt(d2)
            kl = (1 - fl + ndl) * atten * 2.6
            k = 44 / 256 + kl[:, None] * np.array([1.0, 225 / 256, 170 / 256])
            col = np.clip(col * k, 0, 1)
        if mode.endswith("fog"):
            fs, fe = 0.7 * d0, 2.2 * d0
            fog = np.clip((zc - fs) / (fe - fs), 0, 1)[:, None]
            col = col * (1 - fog) + bg * fog
        if mode != "fog":
            ld = lpos - eye
            lz = ld @ f
            if lz > 0.25:
                marker = (W / 2 + FOCAL * (ld @ r) / lz, H / 2 - FOCAL * (ld @ u) / lz, FOCAL / lz * 0.03 * d0)
    edge = np.exp(-0.5 * SIGMA_K ** 2)

    img = np.zeros((H, W, 3))
    img[:] = [0.02, 0.02, 0.05]
    layers = np.zeros((H, W), np.int32)        # translucent layers per pixel
    tiles = np.zeros((H // 32, W // 32), np.int32)  # primitives per 32x32 PVR tile
    big = 0
    drawn = 0
    for i in np.argsort(-zc):  # far to near
        if not ok[i]:
            continue
        ax, ay, bx, by = vx[i] * r1[i], vy[i] * r1[i], -vy[i] * r2[i], vx[i] * r2[i]
        ex, ey = abs(ax) + abs(bx), abs(ay) + abs(by)
        x0, x1 = int(max(0, sx[i] - ex)), int(min(W, sx[i] + ex + 1))
        y0, y1 = int(max(0, sy[i] - ey)), int(min(H, sy[i] + ey + 1))
        if x0 >= x1 or y0 >= y1:
            continue
        drawn += 1
        tiles[y0 // 32:(y1 - 1) // 32 + 1, x0 // 32:(x1 - 1) // 32 + 1] += 1
        big += r1[i] > 32
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5 - sx[i], np.arange(y0, y1) + 0.5 - sy[i])
        # quad-local coordinates in [-1,1] along the two axes = texture (2u-1, 2v-1)
        qa = (gx * ax + gy * ay) / (r1[i] ** 2)
        qb = (gx * bx + gy * by) / (r2[i] ** 2)
        inside = (np.abs(qa) <= 1) & (np.abs(qb) <= 1)
        g = np.clip((np.exp(-0.5 * SIGMA_K ** 2 * (qa * qa + qb * qb)) - edge) / (1 - edge), 0, 1)
        g = np.round(g * 15) / 15  # ARGB4444 alpha
        a = (g * inside * alpha[i])[..., None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + col[i] * a
        layers[y0:y1, x0:x1] += inside
    if marker is not None:  # glow dot where the light is: halo, then core
        mx, my, mr = marker
        gy, gx = np.mgrid[0:H, 0:W]
        rad2 = ((gx + 0.5 - mx) ** 2 + (gy + 0.5 - my) ** 2)
        for rr_, c_, a_ in ((mr * 4, np.array([1.0, 0.82, 0.5]), 0.31), (mr, np.array([1.0, 1.0, 0.88]), 1.0)):
            q = rad2 / (rr_ * rr_)
            a = np.clip((np.exp(-0.5 * SIGMA_K ** 2 * q) - edge) / (1 - edge), 0, 1) * (q <= 1) * a_
            img = img * (1 - a[..., None]) + c_ * a[..., None]
    stats = {
        "drawn": int(drawn),
        "fill": float(layers.mean()),                   # avg layers per pixel
        "fill_p99": int(np.percentile(layers, 99)),
        "fill_max": int(layers.max()),
        "tile_mean": float(tiles.mean()),
        "tile_max": int(tiles.max()),
        "opb_entries": int(tiles.sum()),                # tile-list entries for the frame
        "big": int(big),                                # splats > 32 px radius
    }
    return (np.clip(img, 0, 1) * 255).astype(np.uint8), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("-o", "--out", default="preview.png")
    ap.add_argument("--az", type=float, default=0.6)
    ap.add_argument("--el", type=float, default=0.35)
    ap.add_argument("--dist", type=float, default=7.5)
    ap.add_argument("--size", type=float, default=1.0)
    ap.add_argument("--ty", type=float, default=CAM_TY, help="camera target height")
    args = ap.parse_args()
    img, st = render(load(args.scene), args.az, args.el, args.dist, args.size, ty=args.ty)
    write_png(args.out, img)
    print(f"drew {st['drawn']} splats -> {args.out}")
    print("  fill %.1f layers/px (p99 %d, max %d)  tiles: mean %.0f max %d prims  big %d" % (
        st["fill"], st["fill_p99"], st["fill_max"], st["tile_mean"], st["tile_max"], st["big"]))


if __name__ == "__main__":
    main()
