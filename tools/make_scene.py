#!/usr/bin/env python3
"""
Bake a Gaussian splat scene into the compact .gsp format the Dreamcast demo loads.

Sources:
  procedural            built-in "splat garden" scene (default, no download needed)
  --ply FILE            a standard 3D Gaussian Splatting .ply (INRIA layout)
  --splat FILE          an antimatter15-style .splat file (32 bytes per splat)

Output format (little-endian, matches the SH-4):
  char[4]  magic  "DCGS"
  uint32   version (4)
  uint32   count
  float    camera[4]                default orbit: az, el (radians), dist, target height
  float    box_min[3], box_max[3]   bounds of the subject, splat extents included
  uint32   flags                    bit 0: show the glass display case
  char     title[40]                NUL-padded, shown on the demo's HUD
                                    (header is 96 bytes)
  count x {
      float  pos[3]                 world position (y up)
      uint32 argb                   colour + opacity (A = opacity)
      float  m[3][4]                covariance factor, Sigma = M M^T, stored as
                                    3 columns (x, y, z, n): the splat's axes
                                    scaled by their standard deviations; the
                                    4th floats hold the lighting normal n,
                                    scaled by flatness (0 round .. 1 flat)
  }                                 64 bytes each (two SH-4 cache lines)

Splats are written most-important first, so the demo can drop the tail at
runtime (D-pad) and still keep the splats that matter most.
"""
import argparse
import struct
import sys

import numpy as np

SH_C0 = 0.28209479177387814


# ----------------------------------------------------------------------------
# Covariance helpers
# ----------------------------------------------------------------------------

def quat_to_mat(q):
    """q: (N,4) as (w,x,y,z), normalised here."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3), np.float64)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def cov_from_scale_rot(scale, quat):
    R = quat_to_mat(quat)
    M = R * scale[:, None, :]            # R @ diag(s)
    return M @ np.transpose(M, (0, 2, 1))


def cov_line(tangent, along, across):
    """Ellipsoid stretched along `tangent` (radius `along`), round across it."""
    t = tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
    a2 = (along ** 2)[:, None, None]
    b2 = (across ** 2)[:, None, None]
    I = np.eye(3)[None]
    return b2 * I + (a2 - b2) * t[:, :, None] * t[:, None, :]


def cov_disc(normal, radius, thickness):
    """Flat pancake with the given normal."""
    n = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    r2 = (radius ** 2)[:, None, None]
    t2 = (thickness ** 2)[:, None, None]
    I = np.eye(3)[None]
    return r2 * I + (t2 - r2) * n[:, :, None] * n[:, None, :]


def cov_ball(radius):
    return (radius ** 2)[:, None, None] * np.eye(3)[None]


def hsv(h, s, v):
    h = (h % 1.0) * 6
    i = np.floor(h).astype(int) % 6
    f = h - np.floor(h)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], 1)


# ----------------------------------------------------------------------------
# Procedural scene: "splat garden"
# ----------------------------------------------------------------------------

def procedural(rng):
    parts = []  # (pos, cov, rgb, alpha)

    # 1. Torus knot (2,3) made of splats stretched along the curve.
    n = 5200
    s = rng.uniform(0, 2 * np.pi, n)
    p, q, R0, r0 = 2, 3, 1.5, 0.6

    def knot(s):
        r = R0 + r0 * np.cos(q * s)
        return np.stack([r * np.cos(p * s), 1.6 + r0 * 1.4 * np.sin(q * s), r * np.sin(p * s)], 1)

    c = knot(s)
    tan = knot(s + 1e-3) - c
    # scatter around the tube
    jitter = rng.normal(0, 0.075, (n, 3))
    jitter -= (jitter * tan).sum(1, keepdims=True) * tan / (tan * tan).sum(1, keepdims=True)
    pos = c + jitter
    cov = cov_line(tan, rng.uniform(0.06, 0.13, n), rng.uniform(0.014, 0.026, n))
    rgb = hsv(s / (2 * np.pi) * 2.0, 0.75, 1.0)
    rgb *= (0.55 + 0.45 * np.clip(jitter[:, 1:2] * 8 + 0.5, 0, 1))  # fake top light
    parts.append((pos, cov, rgb, rng.uniform(0.55, 0.95, n)))

    # 2. Ground: flat discs, concentric rings with noise.
    n = 3600
    rad = 6.0 * np.sqrt(rng.uniform(0, 1, n))
    ang = rng.uniform(0, 2 * np.pi, n)
    pos = np.stack([rad * np.cos(ang), rng.normal(0, 0.01, n), rad * np.sin(ang)], 1)
    normal = np.tile([0.0, 1.0, 0.0], (n, 1)) + rng.normal(0, 0.08, (n, 3))
    cov = cov_disc(normal, rng.uniform(0.12, 0.3, n), np.full(n, 0.01))
    ring = 0.5 + 0.5 * np.cos(rad * 3.2 + 0.6 * np.sin(ang * 5))
    base = np.array([0.10, 0.18, 0.32])
    hi = np.array([0.25, 0.75, 0.70])
    rgb = base[None] * (1 - ring[:, None]) + hi[None] * ring[:, None]
    rgb *= np.clip(1.15 - rad[:, None] / 7.0, 0.2, 1)  # fade to the edge
    parts.append((pos, cov, rgb, rng.uniform(0.6, 0.9, n)))

    # 3. Grass blades: thin vertical splats at the edge of the disc.
    n = 1600
    rad = rng.uniform(3.6, 5.6, n)
    ang = rng.uniform(0, 2 * np.pi, n)
    h = rng.uniform(0.15, 0.45, n)
    pos = np.stack([rad * np.cos(ang), h * 0.9, rad * np.sin(ang)], 1)
    lean = rng.normal(0, 0.25, (n, 3))
    lean[:, 1] = 1.0
    cov = cov_line(lean, h, rng.uniform(0.012, 0.02, n))
    rgb = hsv(rng.uniform(0.22, 0.36, n), 0.7, rng.uniform(0.45, 0.9, n))
    parts.append((pos, cov, rgb, rng.uniform(0.7, 1.0, n)))

    # 4. Fireflies / nebula: soft round splats swirling around the knot.
    n = 1000
    t = rng.uniform(0, 1, n)
    ang = t * 6 * np.pi + rng.normal(0, 0.3, n)
    rad = 3.0 + 0.6 * np.sin(t * 9) + rng.normal(0, 0.3, n)
    pos = np.stack([rad * np.cos(ang), 0.4 + t * 3.6, rad * np.sin(ang)], 1)
    big = rng.uniform(0, 1, n) < 0.15
    radius = np.where(big, rng.uniform(0.25, 0.5, n), rng.uniform(0.012, 0.025, n))
    cov = cov_ball(radius)
    rgb = np.where(big[:, None], hsv(0.75 + 0.1 * t, 0.6, 0.6), hsv(0.12 + 0.05 * t, 0.5, 1.0))
    alpha = np.where(big, rng.uniform(0.05, 0.12, n), rng.uniform(0.8, 1.0, n))
    parts.append((pos, cov, rgb, alpha))

    pos = np.concatenate([p[0] for p in parts])
    cov = np.concatenate([p[1] for p in parts])
    rgb = np.concatenate([p[2] for p in parts])
    alpha = np.concatenate([p[3] for p in parts])
    return pos, cov, rgb, alpha


# ----------------------------------------------------------------------------
# Loaders for real captures
# ----------------------------------------------------------------------------

def load_ply(path):
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                sys.exit("bad .ply header")
            header += line
        lines = header.decode("ascii", "replace").splitlines()
        if "format binary_little_endian 1.0" not in lines:
            sys.exit("only binary_little_endian .ply supported")
        count = None
        props = []
        for ln in lines:
            w = ln.split()
            if w[:2] == ["element", "vertex"]:
                count = int(w[2])
            elif w[:1] == ["property"]:
                if w[1] != "float":
                    sys.exit(f"unsupported property type {w[1]}")
                props.append(w[2])
        data = np.frombuffer(f.read(count * 4 * len(props)), dtype="<f4").reshape(count, len(props))
    col = {name: data[:, i].astype(np.float64) for i, name in enumerate(props)}
    pos = np.stack([col["x"], col["y"], col["z"]], 1)
    scale = np.exp(np.stack([col["scale_0"], col["scale_1"], col["scale_2"]], 1))
    quat = np.stack([col["rot_0"], col["rot_1"], col["rot_2"], col["rot_3"]], 1)
    rgb = np.clip(0.5 + SH_C0 * np.stack([col["f_dc_0"], col["f_dc_1"], col["f_dc_2"]], 1), 0, 1)
    alpha = 1 / (1 + np.exp(-col["opacity"]))
    return pos, scale, quat, rgb, alpha


def load_splat(path):
    raw = np.fromfile(path, dtype=np.uint8)
    n = len(raw) // 32
    raw = raw[: n * 32].reshape(n, 32)
    f = raw[:, :24].copy().view("<f4").reshape(n, 6).astype(np.float64)
    pos, scale = f[:, :3], f[:, 3:6]
    rgba = raw[:, 24:28].astype(np.float64) / 255
    quat = (raw[:, 28:32].astype(np.float64) - 128) / 128
    return pos, scale, quat, rgba[:, :3], rgba[:, 3]


def level_rotation(pos, rng, iters=3000, max_tilt_deg=50):
    """Rotation that turns the dominant plane in `pos` (a floor or table)
    horizontal, with the bulk of the object above it."""
    max_tilt_cos = np.cos(np.radians(max_tilt_deg))
    pts = pos[rng.choice(len(pos), min(len(pos), 6000), replace=False)]
    extent = np.percentile(np.linalg.norm(pts - np.median(pts, 0), axis=1), 90)
    thresh = extent * 0.02
    best, best_n = 0, None
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n /= ln
        d = (pts - a) @ n
        off = d[np.abs(d) >= thresh]
        # Orient n towards the bulk of the scene: a floor or table then has
        # n pointing up, a ceiling has n pointing down.
        if len(off) and (off > 0).mean() < 0.5:
            n, d, off = -n, -d, -off
        # Captures are roughly upright already (after --flip-y): only correct
        # tilt, and only accept a surface underneath (never a wall or ceiling).
        if n[1] < max_tilt_cos:
            continue
        # A supporting surface has (almost) the whole scene on one side of it.
        if len(off) and (off > 0).mean() < 0.95:
            continue
        count = (np.abs(d) < thresh).sum()
        if count > best:
            best, best_n = count, n
    if best_n is None:
        print("auto-level: no supporting plane found, leaving orientation alone")
        return np.eye(3)
    n = best_n
    print(f"auto-level: plane holds {best}/{len(pts)} sample points, normal {n.round(3)}")
    # Rodrigues: rotate n onto +y.
    y = np.array([0.0, 1.0, 0.0])
    v, cth = np.cross(n, y), float(n @ y)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if cth > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + cth)


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--ply")
    src.add_argument("--splat")
    ap.add_argument("-o", "--out", default="romdisk/scene.gsp")
    ap.add_argument("-n", "--max", type=int, default=16000, help="keep at most this many splats")
    ap.add_argument("--flip-y", action="store_true", help="flip Y (most captures are y-down)")
    ap.add_argument("--size", type=float, default=3.0, help="fit scene into this radius")
    ap.add_argument("--auto-level", action="store_true",
                    help="find the floor/table plane (RANSAC) and make its normal point up")
    ap.add_argument("--rot", help="level the capture: rotate by rx,ry,rz degrees (after --flip-y)")
    ap.add_argument("--lift", type=float, default=1.3, help="height of the object's centre (camera target)")
    ap.add_argument("--keep-radius", type=float, default=2.5,
                    help="drop splats further than this many --size units from the centre "
                         "(lower = spend the splat budget on the subject)")
    ap.add_argument("--title", default="", help="scene title for the demo's HUD")
    ap.add_argument("--case", action="store_true", help="show the glass display case around it")
    ap.add_argument("--camera", default="0.6,0.3,10,1.3",
                    help="default orbit camera: az,el,dist,target_y")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--procedural", default="garden",
                    help="with no --ply/--splat: which built-in scene (garden, galaxy, jellyfish, "
                         "aurora, fireworks, orrery)")
    args = ap.parse_args()

    if args.ply or args.splat:
        pos, scale, quat, rgb, alpha = load_ply(args.ply) if args.ply else load_splat(args.splat)
        print(f"loaded {len(pos)} splats")
        keep = alpha > 1 / 64
        pos, scale, quat, rgb, alpha = pos[keep], scale[keep], quat[keep], rgb[keep], alpha[keep]
        # Centre on the dense core and fit to --size.
        centre = np.median(pos, 0)
        pos = pos - centre
        r = np.percentile(np.linalg.norm(pos, axis=1), 85)
        k = args.size / r
        pos *= k
        scale *= k
        # Drop far-flung background and giant splats: they cost the most fill.
        dist = np.linalg.norm(pos, axis=1)
        keep = (dist < args.size * args.keep_radius) & (scale.max(1) < args.size * 0.25)
        pos, scale, quat, rgb, alpha = pos[keep], scale[keep], quat[keep], rgb[keep], alpha[keep]
        # Importance: how much the splat contributes on screen.
        s = np.sort(scale, 1)
        importance = alpha * s[:, 2] * s[:, 1]
        cov = None
    else:
        rng = np.random.default_rng(args.seed)
        weight = 1.0
        if args.procedural == "garden":
            pos, cov, rgb, alpha = procedural(rng)
        else:
            import procedural_scenes
            pos, cov, rgb, alpha, weight = procedural_scenes.SCENES[args.procedural](rng)
        print(f"procedural {args.procedural}: {len(pos)} splats")
        ev = np.linalg.eigvalsh(cov)
        importance = alpha * np.sqrt(ev[:, 2] * ev[:, 1]) * weight
        scale = quat = None

    order = np.argsort(-importance)[: args.max]
    pos, rgb, alpha = pos[order], rgb[order], alpha[order]
    if cov is None:
        cov = cov_from_scale_rot(scale[order], quat[order])
    else:
        cov = cov[order]

    if args.flip_y:
        F = np.diag([1.0, -1.0, 1.0])
        pos = pos @ F
        cov = F @ cov @ F

    if args.auto_level:
        R = level_rotation(pos, np.random.default_rng(args.seed))
        pos = pos @ R.T
        cov = R @ cov @ R.T

    if args.rot:
        rx, ry, rz = np.radians([float(v) for v in args.rot.split(",")])
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        pos = pos @ R.T
        cov = R @ cov @ R.T

    if args.ply or args.splat:
        # Centre the object's bounding box on the demo's camera target.
        lo, hi = np.percentile(pos, 2, 0), np.percentile(pos, 98, 0)
        pos = pos - (lo + hi) / 2 + np.array([0.0, args.lift, 0.0])

    # The display case must contain every splat, including its visible
    # extent (centre +- 2 sigma per axis). Size it on the 0.5..99.5 percentile
    # of those extents and drop the stray floaters that fall outside.
    sig = np.sqrt(np.maximum(np.diagonal(cov, axis1=1, axis2=2), 0))
    box_lo = np.percentile(pos - 2 * sig, 0.5, 0)
    box_hi = np.percentile(pos + 2 * sig, 99.5, 0)
    if args.case:
        inside = np.all((pos - 2 * sig >= box_lo) & (pos + 2 * sig <= box_hi), axis=1)
        print(f"case: dropped {int((~inside).sum())} splats outside the glass")
        pos, cov, rgb, alpha = pos[inside], cov[inside], rgb[inside], alpha[inside]

    # Factor Sigma = M M^T (M = eigenvectors * sqrt(eigenvalues)): the demo
    # pushes M's columns through the view matrix with ftrv.
    w, V = np.linalg.eigh(cov)
    M = V * np.sqrt(np.maximum(w, 1e-12))[:, None, :]

    n = len(pos)
    rec = np.zeros(n, dtype=[("pos", "<f4", 3), ("argb", "<u4"), ("m", "<f4", (3, 4))])
    rec["pos"] = pos
    rec["m"][:, :, :3] = np.transpose(M, (0, 2, 1))  # row j of rec.m = column j of M
    # Lighting normal in the padding floats: the splat's shortest axis, scaled
    # by how flat the splat is (0 = round, 1 = a flat disc). The demo lights
    # round splats evenly and flat ones by their facing. eigh sorts ascending,
    # so column 0 is the shortest axis.
    flat = 1.0 - np.sqrt(np.maximum(w[:, 0], 0) / np.maximum(w[:, 1], 1e-12))
    rec["m"][:, :, 3] = V[:, :, 0] * np.clip(flat, 0, 1)[:, None]
    c8 = np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint32)
    a8 = np.clip(np.rint(alpha * 255), 1, 255).astype(np.uint32)
    rec["argb"] = (a8 << 24) | (c8[:, 0] << 16) | (c8[:, 1] << 8) | c8[:, 2]

    with open(args.out, "wb") as f:
        cam = [float(v) for v in args.camera.split(",")]
        title = args.title.upper().encode("ascii", "replace")[:39]
        f.write(b"DCGS" + struct.pack("<II4f3f3fI40s", 4, n, *cam, *box_lo, *box_hi, int(args.case), title))
        f.write(rec.tobytes())
    print(f"wrote {n} splats -> {args.out} ({64 + rec.nbytes} bytes)")
    lo, hi = pos.min(0), pos.max(0)
    print(f"bounds {lo.round(2)} .. {hi.round(2)}")


if __name__ == "__main__":
    main()
