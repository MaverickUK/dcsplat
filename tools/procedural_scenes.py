"""
Procedural scenes for make_scene.py (--procedural NAME): splat sculptures
built from maths, so they need no download and carry no capture licence.
Each returns (pos, cov, rgb, alpha, weight) with y up, roughly centred on the demo's
camera target (y about 1.3-1.6) and within a radius of about 6.

Most splats are kept small: the PowerVR is fill-rate bound, so big soft
splats are used sparingly, for glows and haze.
"""
import numpy as np

from make_scene import cov_ball, cov_disc, cov_line, hsv


def _cat(parts):
    """Join parts of (pos, cov, rgb, alpha[, weight]). The weight scales a
    splat's importance: the demo draws the most important first, and at low
    detail only those, so it says which parts of a scene matter most."""
    w = [p[4] if len(p) > 4 else np.ones(len(p[0])) for p in parts]
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4)) + (np.concatenate(w),)


def _rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _sphere_dirs(rng, n):
    d = rng.normal(0, 1, (n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# Spiral galaxy: two arms of blue-white stars with pink star-forming knots,
# dark dust lanes on their inner edge, a warm core and a sprinkling of
# foreground stars. Tilted so the camera sees the spiral.
# ----------------------------------------------------------------------------

def galaxy(rng):
    parts = []
    r0, pitch = 0.35, 1.9

    def arm_point(r, arm, lag=0.0):
        th = arm * np.pi + pitch * np.log(r / r0) - lag
        return np.stack([r * np.cos(th), np.zeros_like(r), r * np.sin(th)], 1)

    # arm stars
    n = 7200
    arm = rng.integers(0, 2, n)
    r = r0 + 3.9 * rng.uniform(0, 1, n) ** 1.25
    c = arm_point(r, arm)
    spread = 0.10 + 0.06 * r
    pos = c + np.stack([rng.normal(0, 1, n) * spread, rng.normal(0, 0.05, n), rng.normal(0, 1, n) * spread], 1)
    knot = rng.uniform(0, 1, n) < 0.08
    radius = np.where(knot, rng.uniform(0.04, 0.08, n), rng.uniform(0.012, 0.028, n))
    rgb = np.where(knot[:, None], hsv(np.full(n, 0.94), 0.55, 1.0),
                   hsv(rng.uniform(0.55, 0.66, n), rng.uniform(0.05, 0.35, n), rng.uniform(0.7, 1.0, n)))
    alpha = np.where(knot, rng.uniform(0.35, 0.6, n), rng.uniform(0.75, 1.0, n))
    parts.append((pos, cov_ball(radius), rgb, alpha))

    # dust lanes: dark flat discs on the inner (trailing) edge of each arm
    n = 1800
    arm = rng.integers(0, 2, n)
    r = r0 + 0.3 + 3.4 * rng.uniform(0, 1, n)
    pos = arm_point(r, arm, lag=0.32) + np.stack(
        [rng.normal(0, 0.08, n), rng.normal(0, 0.02, n), rng.normal(0, 0.08, n)], 1)
    normal = np.tile([0.0, 1.0, 0.0], (n, 1)) + rng.normal(0, 0.1, (n, 3))
    rgb = np.tile([0.10, 0.06, 0.05], (n, 1)) * rng.uniform(0.7, 1.2, (n, 1))
    parts.append((pos, cov_disc(normal, rng.uniform(0.07, 0.16, n), np.full(n, 0.01)), rgb,
                  rng.uniform(0.35, 0.55, n)))

    # core: dense warm stars, a flattened ball
    n = 2400
    pos = np.stack([rng.normal(0, 0.42, n), rng.normal(0, 0.18, n), rng.normal(0, 0.42, n)], 1)
    rgb = hsv(rng.uniform(0.08, 0.13, n), rng.uniform(0.25, 0.55, n), rng.uniform(0.8, 1.0, n))
    parts.append((pos, cov_ball(rng.uniform(0.014, 0.035, n)), rgb, rng.uniform(0.7, 1.0, n)))

    # core glow: a few big, faint splats
    n = 40
    pos = rng.normal(0, 0.15, (n, 3)) * [1, 0.4, 1]
    parts.append((pos, cov_ball(rng.uniform(0.3, 0.75, n)), hsv(np.full(n, 0.1), 0.45, 1.0),
                  rng.uniform(0.05, 0.1, n)))

    # foreground stars all around
    n = 900
    pos = _sphere_dirs(rng, n) * rng.uniform(5.0, 8.0, (n, 1))
    parts.append((pos, cov_ball(rng.uniform(0.012, 0.022, n)),
                  hsv(rng.uniform(0.0, 1.0, n), 0.15, 1.0), rng.uniform(0.6, 1.0, n)))

    pos, cov, rgb, alpha, weight = _cat(parts)
    R = _rot_x(24)
    pos = pos @ R.T + [0.0, 1.6, 0.0]
    cov = R @ cov @ R.T
    return pos, cov, rgb, alpha, weight


# ----------------------------------------------------------------------------
# Jellyfish: three translucent bells of flat splats with bright rims, swaying
# tentacles and frilly oral arms, in drifting marine snow.
# ----------------------------------------------------------------------------

def _jelly(rng, centre, size, hue):
    parts = []
    # bell: a flattened dome of discs facing outwards
    n = int(2100 * size)
    cmax = np.cos(np.radians(98))
    ct = 1 - rng.uniform(0, 1, n) * (1 - cmax)          # area-uniform on the dome
    phi = np.arccos(ct)
    th = rng.uniform(0, 2 * np.pi, n)
    sx, sy = size, 0.68 * size
    x, y, z = sx * np.sin(phi) * np.cos(th), sy * np.cos(phi), sx * np.sin(phi) * np.sin(th)
    normal = np.stack([x / sx ** 2, y / sy ** 2, z / sx ** 2], 1)
    u = phi / phi.max()                                    # 0 top .. 1 rim
    pos = np.stack([x, y, z], 1) + centre
    rim = np.clip((u - 0.85) / 0.15, 0, 1)
    rgb = hsv(hue + 0.04 * np.sin(th * 3), 0.55 - 0.3 * rim, 0.75 + 0.25 * rim)
    alpha = 0.16 + 0.12 * (1 - u) + 0.5 * rim
    parts.append((pos, cov_disc(normal, rng.uniform(0.05, 0.1, n) * size, np.full(n, 0.01 * size)),
                  rgb, alpha))

    # four glowing gonads inside the bell
    n = int(360 * size)
    k = rng.integers(0, 4, n)
    a = k * np.pi / 2 + np.pi / 4 + rng.normal(0, 0.25, n)
    rr = 0.38 * size + rng.normal(0, 0.06, n) * size
    pos = np.stack([rr * np.cos(a), 0.38 * size + rng.normal(0, 0.05, n) * size, rr * np.sin(a)], 1) + centre
    parts.append((pos, cov_ball(rng.uniform(0.02, 0.04, n) * size), hsv(np.full(n, hue + 0.08), 0.7, 1.0),
                  rng.uniform(0.45, 0.7, n)))

    # tentacles from the rim, swaying as they hang
    ntent, per = 14, int(110 * size + 40)
    length = 3.0 * size
    i = np.repeat(np.arange(ntent), per)
    t = np.tile(np.linspace(0, 1, per), ntent)
    a0 = i * 2 * np.pi / ntent
    ph = rng.uniform(0, 2 * np.pi, ntent)[i]

    def tentacle(t):
        rr = size * 0.95 * (1 - 0.25 * t)
        sway = 0.22 * size * np.sin(2.2 * np.pi * t + ph) * t
        return np.stack([rr * np.cos(a0) + sway * np.cos(a0 + 1.3),
                         -0.1 * size - length * t,
                         rr * np.sin(a0) + sway * np.sin(a0 + 1.3)], 1)

    c = tentacle(t)
    tan = tentacle(t + 1e-3) - c
    parts.append((c + centre, cov_line(tan, np.full(len(t), 0.05 * size), np.full(len(t), 0.008 * size)),
                  hsv(np.full(len(t), hue - 0.03), 0.35, 0.95), 0.75 * (1 - t) + 0.1))

    # oral arms: four frilly ribbons twisting down the middle
    n = int(900 * size)
    k = rng.integers(0, 4, n)
    t = rng.uniform(0, 1, n)
    a = k * np.pi / 2 + 3.5 * np.pi * t
    rr = 0.14 * size * (1 + 0.6 * t)
    pos = np.stack([rr * np.cos(a), -0.05 * size - 1.6 * size * t, rr * np.sin(a)], 1)
    pos += rng.normal(0, 0.05 * size, (n, 3)) + centre
    parts.append((pos, cov_disc(_sphere_dirs(rng, n), rng.uniform(0.04, 0.07, n) * size,
                                np.full(n, 0.008 * size)),
                  hsv(np.full(n, hue + 0.05), 0.6, 1.0), 0.5 * (1 - t) + 0.15))
    return parts


def jellyfish(rng):
    parts = []
    parts += _jelly(rng, np.array([0.2, 2.6, 0.0]), 1.15, 0.92)
    parts += _jelly(rng, np.array([-2.3, 3.4, -1.2]), 0.7, 0.53)
    parts += _jelly(rng, np.array([2.2, 1.5, 1.3]), 0.55, 0.76)
    n = 1500                                               # marine snow
    pos = np.stack([rng.uniform(-5, 5, n), rng.uniform(-0.5, 5.5, n), rng.uniform(-5, 5, n)], 1)
    parts.append((pos, cov_ball(rng.uniform(0.008, 0.018, n)), hsv(np.full(n, 0.55), 0.15, 1.0),
                  rng.uniform(0.4, 0.85, n)))
    return _cat(parts)


# ----------------------------------------------------------------------------
# Aurora: three folded curtains of light, green at the foot to violet at the
# top, over a snowfield ringed with dark pines, under the stars.
# ----------------------------------------------------------------------------

def aurora(rng):
    parts = []
    # Thin vertical rays, high and far off: auroras are mostly empty sky, and
    # the PowerVR pays for every layer of every pixel. The demo's camera
    # orbits the scene, so the curtains are arcs most of the way round it.
    for rad0, y0, a0, span, ph, n in ((7.0, 3.0, 0.0, 4.4, 0.0, 3400), (8.2, 3.5, 3.0, 4.0, 2.1, 3000),
                                      (6.2, 2.7, 4.9, 2.6, 4.0, 2000)):
        a = a0 + rng.uniform(0, span, n)
        h = rng.uniform(0, 1, n) ** 1.6                      # denser at the foot
        rr = rad0 + 0.9 * np.sin(a * 2.3 + ph) + 0.35 * np.sin(a * 7.1 + ph)
        H = 2.6 + 0.9 * np.sin(a * 3.1 + ph)
        y = y0 + 0.5 * np.sin(a * 1.7 + ph * 2) + h * H
        pos = np.stack([rr * np.cos(a), y, rr * np.sin(a)], 1) + rng.normal(0, 0.02, (n, 3))
        tan = np.tile([0.0, 1.0, 0.0], (n, 1)) + rng.normal(0, 0.04, (n, 3))
        hue = 0.37 - 0.08 * h + 0.5 * np.clip(h - 0.6, 0, 1)    # green -> teal -> violet
        ripple = 0.4 + 0.6 * np.sin(a * 22.0 + ph * 3) ** 4
        rgb = hsv(hue, 0.7, 1.0) * ripple[:, None]
        alpha = 0.05 + 0.35 * (1 - h) ** 1.5
        parts.append((pos, cov_line(tan, rng.uniform(0.2, 0.35, n), rng.uniform(0.012, 0.02, n)), rgb, alpha,
                      np.full(n, 8.0)))       # the curtains first

    n = 2600                                               # snowfield, tinted by the sky
    rad = 6.5 * np.sqrt(rng.uniform(0, 1, n))
    ang = rng.uniform(0, 2 * np.pi, n)
    pos = np.stack([rad * np.cos(ang), rng.normal(0, 0.01, n), rad * np.sin(ang)], 1)
    normal = np.tile([0.0, 1.0, 0.0], (n, 1)) + rng.normal(0, 0.05, (n, 3))
    glow = np.clip(rad / 6.5, 0, 1)[:, None] ** 2         # the sky lights the far snow
    rgb = (np.array([0.42, 0.48, 0.62]) * (1 - 0.5 * glow) + np.array([0.25, 0.75, 0.5]) * 0.5 * glow)
    rgb = rgb * np.clip(1.15 - rad[:, None] / 8.0, 0.3, 1)
    parts.append((pos, cov_disc(normal, rng.uniform(0.14, 0.3, n), np.full(n, 0.01)), rgb,
                  rng.uniform(0.6, 0.9, n)))

    ntree, per = 22, 70                                    # pines around the edge
    a = rng.uniform(0, 2 * np.pi, ntree)
    rr = rng.uniform(4.8, 6.2, ntree)
    hgt = rng.uniform(0.9, 1.6, ntree)
    i = np.repeat(np.arange(ntree), per)
    t = rng.uniform(0, 1, len(i))
    w = (1 - t) * 0.32 * hgt[i]
    b = rng.uniform(0, 2 * np.pi, len(i))
    base = np.stack([rr[i] * np.cos(a[i]), t * hgt[i], rr[i] * np.sin(a[i])], 1)
    pos = base + np.stack([w * np.cos(b), np.zeros_like(w), w * np.sin(b)], 1) * 0.5
    tan = np.stack([np.cos(b), -0.4 * np.ones_like(b), np.sin(b)], 1)
    parts.append((pos, cov_line(tan, w * 0.6 + 0.03, np.full(len(i), 0.02)),
                  np.tile([0.05, 0.12, 0.10], (len(i), 1)), np.full(len(i), 0.95), np.full(len(i), 3.0)))

    n = 1300                                               # stars
    d = _sphere_dirs(rng, n)
    d[:, 1] = np.abs(d[:, 1]) * 0.8 + 0.2
    pos = d * 9.0 + [0, 0.5, 0]
    parts.append((pos, cov_ball(rng.uniform(0.015, 0.03, n)), hsv(rng.uniform(0, 1, n), 0.1, 1.0),
                  rng.uniform(0.5, 1.0, n)))
    return _cat(parts)


# ----------------------------------------------------------------------------
# Fireworks over water: peony bursts of streaks drooping under gravity, a
# gold willow, rising trails, and their reflections broken up in the water.
# ----------------------------------------------------------------------------

def fireworks(rng):
    parts = []
    bursts = [((-2.2, 3.6, -1.0), 0.95, 1.4), ((1.6, 4.4, -1.8), 0.55, 1.6), ((0.4, 2.9, 0.8), 0.33, 1.1),
              ((2.8, 2.6, 0.6), 0.75, 0.9), ((-0.8, 4.9, -2.8), 0.15, 1.5)]
    for centre, hue, R in bursts:
        ndir, per = 150, 9
        d = np.repeat(_sphere_dirs(rng, ndir), per, 0)
        u = np.tile(np.linspace(0.35, 1.0, per), ndir)

        def path(u):
            return d * R * u[:, None] + np.stack([np.zeros_like(u), -0.35 * R * u ** 2, np.zeros_like(u)], 1)

        pos = path(u) + centre
        tan = path(u + 1e-3) - path(u)
        rgb = hsv(np.full(len(u), hue) + rng.normal(0, 0.02, len(u)), 0.75 - 0.5 * u ** 4, 0.5 + 0.5 * u)
        parts.append((pos, cov_line(tan, np.full(len(u), 0.06 * R), np.full(len(u), 0.012)), rgb, 0.2 + 0.75 * u))
        heads = np.arange(per - 1, len(u), per)               # a bright spark at each tip
        parts.append((pos[heads], cov_ball(np.full(ndir, 0.035)), hsv(np.full(ndir, hue), 0.3, 1.0),
                      np.full(ndir, 0.95)))

    # gold willow: long drooping trails
    ndir, per = 70, 22
    d = _sphere_dirs(rng, ndir)
    d[:, 1] = np.abs(d[:, 1]) * 0.6 + 0.1
    d = np.repeat(d, per, 0)
    u = np.tile(np.linspace(0.1, 1.0, per), ndir)
    centre = np.array([-0.2, 4.2, -0.4])

    def willow(u):
        return d * 1.5 * u[:, None] + np.stack([np.zeros_like(u), -2.4 * u ** 2, np.zeros_like(u)], 1)

    pos = willow(u) + centre
    tan = willow(u + 1e-3) - willow(u)
    parts.append((pos, cov_line(tan, np.full(len(u), 0.07), np.full(len(u), 0.01)),
                  hsv(np.full(len(u), 0.11), 0.7, 1.0 - 0.5 * u), 0.85 - 0.6 * u))

    # rising trails
    for x, z, top in ((1.0, 1.4, 2.4), (-1.6, 0.4, 3.0)):
        n = 160
        t = rng.uniform(0, 1, n)
        pos = np.stack([x + 0.05 * np.sin(t * 9), t * top, z + rng.normal(0, 0.02, n)], 1)
        parts.append((pos, cov_line(np.tile([0.0, 1.0, 0.0], (n, 1)), np.full(n, 0.05), np.full(n, 0.01)),
                      hsv(np.full(n, 0.08), 0.6, 0.9), 0.15 + 0.6 * t))

    # reflections: everything above, mirrored and broken up by ripples
    pos, cov, rgb, alpha, _ = _cat(parts)
    pick = rng.uniform(0, 1, len(pos)) < 0.3
    F = np.diag([1.0, -1.0, 1.0])
    rpos = pos[pick] @ F
    rpos[:, 1] *= 0.55
    rpos[:, 0] += 0.06 * np.sin(rpos[:, 1] * 20)
    parts.append((rpos, F @ cov[pick] @ F * [[1, 1, 1], [1, 0.4, 1], [1, 1, 1]], rgb[pick] * 0.55,
                  alpha[pick] * 0.45, np.full(int(pick.sum()), 0.5)))

    n = 1600                                               # dark water
    rad = 6.5 * np.sqrt(rng.uniform(0, 1, n))
    ang = rng.uniform(0, 2 * np.pi, n)
    pos = np.stack([rad * np.cos(ang), rng.normal(-0.02, 0.01, n), rad * np.sin(ang)], 1)
    parts.append((pos, cov_disc(np.tile([0.0, 1.0, 0.0], (n, 1)), rng.uniform(0.15, 0.3, n), np.full(n, 0.01)),
                  np.tile([0.03, 0.05, 0.10], (n, 1)), rng.uniform(0.7, 0.9, n), np.full(n, 0.3)))
    return _cat(parts)


# ----------------------------------------------------------------------------
# Orrery: a brass clockwork solar system. A glowing sun on a stepped brass
# base, six planets on arms and posts, a ringed giant, dotted orbits.
# ----------------------------------------------------------------------------

def _planet(rng, centre, r, hue, banded=False):
    n = int(500 + 2600 * r)
    d = _sphere_dirs(rng, n)
    pos = centre + d * r
    lat = d[:, 1]
    if banded:
        band = 0.5 + 0.5 * np.sin(lat * 14 + 0.6 * np.sin(lat * 5))
        rgb = hsv(hue + 0.03 * band, 0.45 + 0.2 * band, 0.6 + 0.4 * band)
    else:
        rgb = hsv(np.full(n, hue) + rng.normal(0, 0.015, n), 0.55, rng.uniform(0.75, 1.0, n))
    return (pos, cov_disc(d, np.full(n, 0.11 * r + 0.012), np.full(n, 0.006)), rgb, np.full(n, 0.95))


def orrery(rng):
    parts = []
    hub = np.array([0.0, 1.5, 0.0])
    brass = lambda n, v=1.0: hsv(np.full(n, 0.11), 0.6, v * rng.uniform(0.7, 1.0, n))

    n = 900                                                # sun
    d = _sphere_dirs(rng, n)
    parts.append((hub + d * 0.32, cov_disc(d, np.full(n, 0.06), np.full(n, 0.01)),
                  hsv(rng.uniform(0.09, 0.13, n), 0.6, 1.0), np.full(n, 0.95)))
    n = 24                                                 # corona
    parts.append((hub + rng.normal(0, 0.05, (n, 3)), cov_ball(rng.uniform(0.4, 0.65, n)),
                  hsv(np.full(n, 0.08), 0.7, 1.0), rng.uniform(0.04, 0.07, n)))

    # base: a stepped brass drum and a column up to the sun
    for y, r, n in ((0.0, 1.1, 1500), (0.18, 0.75, 900), (0.36, 0.45, 500)):
        rad = r * np.sqrt(rng.uniform(0, 1, n))
        a = rng.uniform(0, 2 * np.pi, n)
        pos = np.stack([rad * np.cos(a), np.full(n, y + 0.18), rad * np.sin(a)], 1)
        parts.append((pos, cov_disc(np.tile([0.0, 1.0, 0.0], (n, 1)), np.full(n, 0.05), np.full(n, 0.005)),
                      brass(n, 0.85) * (0.75 + 0.25 * np.cos(rad * 30))[:, None], np.full(n, 0.95)))
        a = rng.uniform(0, 2 * np.pi, n // 2)              # its rim
        pos = np.stack([r * np.cos(a), y + rng.uniform(0, 0.18, n // 2), r * np.sin(a)], 1)
        nrm = np.stack([np.cos(a), np.zeros_like(a), np.sin(a)], 1)
        parts.append((pos, cov_disc(nrm, np.full(n // 2, 0.04), np.full(n // 2, 0.005)), brass(n // 2, 0.6),
                      np.full(n // 2, 0.95)))
    n = 300
    t = rng.uniform(0.54, 1.2, n)
    parts.append((np.stack([rng.normal(0, 0.02, n), t, rng.normal(0, 0.02, n)], 1),
                  cov_line(np.tile([0.0, 1.0, 0.0], (n, 1)), np.full(n, 0.06), np.full(n, 0.035)),
                  brass(n), np.full(n, 0.95)))

    planets = [(0.75, 0.07, 0.07, False, 0.4), (1.15, 0.1, 0.13, False, 2.2), (1.6, 0.12, 0.58, False, 4.0),
               (2.1, 0.09, 0.02, False, 5.3), (2.75, 0.26, 0.08, True, 1.1), (3.45, 0.2, 0.13, True, 3.0)]
    for k, (orbit, r, hue, banded, a) in enumerate(planets):
        arm_y = 1.0 - 0.07 * k
        p = np.array([orbit * np.cos(a), 1.5, orbit * np.sin(a)])
        parts.append(_planet(rng, p, r, hue, banded))
        n = int(orbit * 70)                                # arm out from the column
        t = rng.uniform(0.02, 1.0, n)
        pos = np.stack([p[0] * t, np.full(n, arm_y), p[2] * t], 1)
        parts.append((pos, cov_line(np.tile([np.cos(a), 0.0, np.sin(a)], (n, 1)), np.full(n, 0.05), np.full(n, 0.012)),
                      brass(n), np.full(n, 0.95)))
        n = 40                                             # post up to the planet
        t = rng.uniform(arm_y, 1.5 - r, n)
        parts.append((np.stack([np.full(n, p[0]), t, np.full(n, p[2])], 1),
                      cov_line(np.tile([0.0, 1.0, 0.0], (n, 1)), np.full(n, 0.04), np.full(n, 0.01)),
                      brass(n), np.full(n, 0.95)))
        n = int(orbit * 110)                               # dotted orbit
        a2 = rng.uniform(0, 2 * np.pi, n)
        parts.append((np.stack([orbit * np.cos(a2), np.full(n, 1.5), orbit * np.sin(a2)], 1),
                      cov_ball(np.full(n, 0.01)), hsv(np.full(n, 0.6), 0.2, 0.8), np.full(n, 0.5)))
        if k == 4:                                         # the ringed giant
            n = 1800
            rr = rng.uniform(r * 1.4, r * 2.3, n)
            a2 = rng.uniform(0, 2 * np.pi, n)
            ring = np.stack([rr * np.cos(a2), np.zeros(n), rr * np.sin(a2)], 1)
            R = _rot_x(26)
            gap = (np.abs(rr - r * 1.85) > 0.02 * r * 4)
            parts.append(((ring @ R.T + p)[gap], cov_ball(np.full(n, 0.014))[gap],
                          hsv(np.full(n, 0.1), 0.3, 0.6 + 0.4 * np.sin(rr * 40) ** 2)[gap], np.full(n, 0.8)[gap]))
    return _cat(parts)


SCENES = {
    "galaxy": galaxy,
    "jellyfish": jellyfish,
    "aurora": aurora,
    "fireworks": fireworks,
    "orrery": orrery,
}
