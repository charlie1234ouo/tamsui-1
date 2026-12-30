"""Tamsui senrin fireworks, portrait cut, Danjiang Bridge as hero.

Companion to the landscape ``tamsui`` episode, following a portrait
reference: the deck arcs diagonally across the frame (far end high
left, near end low right, widening with perspective), the single
pylon stands right of centre with the Danjiang Bridge's twisted,
dancer-like taper, stay cables fan to the long left span, Guanyin
Mountain sits dark behind the far shore, and the river fills the
lower half.  The sparse sparks of the reference are replaced by a
Japanese senrin barrage -- many round, two-tone, multicoloured
peony blooms packed across the upper sky, kept behind and beside
the pylon so its silhouette stays clean.

Timeline matches the approved landscape cut: the bridge builds
itself first (deck growing, pylon rising, cables one by one, lamps
last), then the senrin blooms open one by one.  Every filament is
a code character laid along its ray.
"""
import numpy as np

from engine import renderer, sampling
from engine.episode import Episode
from engine.geometry import Part, lerp, smooth, tube, unit
from engine.lighting import Lights
from engine.timeline import Cue

COLOURS = ("red", "gold", "pink", "green", "cyan", "violet")
PAIRS = [("red", "gold"), ("cyan", "green"), ("pink", "violet"),
         ("green", "gold"), ("violet", "cyan"), ("gold", "red"),
         ("cyan", "pink"), ("pink", "gold"), ("green", "cyan"),
         ("red", "violet")]
TOWER_X = 0.49           # ~68% of the portrait width
WATER_Y = -0.62          # top edge of the river slope


def deck_point(s):
    """Centreline of the arcing deck, s=0 far left, s=1 near right.

    The deck curves in plan view -- far end running away to the
    left, bending toward the viewer at the near right -- and both
    ends run straight out of the frame edges, as in the reference.
    At the pylon (s~0.65) the centreline still passes at z=0.17,
    between the two palms.
    """
    s = np.asarray(s, float)
    x = lerp(-2.05, 1.85, s)
    y = lerp(-0.28, -0.70, s ** 1.15) \
        + 0.020 * np.sin(np.pi * s)
    z = lerp(-0.95, 0.85, s ** 1.55) \
        + 0.22 * np.sin(np.pi * s ** 0.9)
    return np.stack([x, y, z], -1)


def deck_normal(s):
    """Plan-view unit normal of the deck arc, pointing to the
    front (viewer) edge."""
    s = np.asarray(s, float)
    e = 0.001
    tan = deck_point(np.clip(s + e, 0, 1)) \
        - deck_point(np.clip(s - e, 0, 1))
    normal = np.stack([-tan[..., 2], np.zeros_like(tan[..., 0]),
                       tan[..., 0]], -1)
    return normal / np.linalg.norm(normal, axis=-1, keepdims=True)


def river_z(y):
    """Depth of the sloped river sheet at height y."""
    return lerp(-1.15, 0.95, np.clip((WATER_Y - y) / 2.03, 0, 1))


class Cloud:
    """Points of one colour: centre, ray offset, tangent, timing."""

    def __init__(self):
        self.rows = {name: [] for name in COLOURS + ("willow",)}

    def add(self, colour, centre, offset, tangent, frac, droop, size,
            start, tone, refl=False, grav=0.0, burst=True,
            rise=0.0):
        n = len(frac)
        self.rows[colour].append((
            np.broadcast_to(np.asarray(centre, float), (n, 3)).copy(),
            np.asarray(offset, float), unit(np.asarray(tangent, float)),
            np.asarray(frac, float), np.full(n, droop),
            np.asarray(size, float), np.full(n, start),
            np.asarray(tone, float), np.full(n, refl),
            np.full(n, grav), np.full(n, burst),
            np.full(n, rise)))

    def build(self):
        out = {}
        keys = ("centre", "offset", "tangent", "frac", "droop", "size",
                "start", "tone", "refl", "grav", "burst", "rise")
        for colour, rows in self.rows.items():
            out[colour] = dict(zip(keys, [
                np.concatenate([r[i] for r in rows]) for i in range(12)]))
        return out


def reflection(cloud, rng, primary, secondary, cx, cy, offset, tangent,
               frac, inner, size, start):
    """Squashed mirror on the river slope plus a short light column."""
    keep = np.arange(len(frac)) % 5 == 0
    rcy = -0.92 - (cy - 0.35) * 0.34
    roffset = offset[keep] * [0.90, -0.30, 0.0]
    rtangent = tangent[keep] * [1.0, -0.30, 0.0]
    for colour, mask in ((primary, ~inner[keep]),
                         (secondary, inner[keep])):
        if mask.sum():
            cloud.add(colour, (cx, rcy, float(river_z(rcy)) + 0.06),
                      roffset[mask], rtangent[mask], frac[keep][mask],
                      0.0, size[keep][mask] * 1.15, start + 0.4,
                      np.full(mask.sum(), 0.06), refl=True)
    n = 26
    sx = cx + rng.normal(0, 0.13, n)
    sy = rng.uniform(rcy - 0.55, rcy + 0.12, n)
    cloud.add(primary, (0, 0, 0),
              np.stack([sx, sy, river_z(sy) + 0.06], -1),
              np.tile([0.0, 1.0, 0.0], (n, 1)), np.full(n, 0.5), 0.0,
              rng.uniform(0.024, 0.042, n), start + 0.55,
              np.full(n, 0.05), refl=True, burst=False)


def add_riser(cloud, colour, centre, start, rise=0.9,
              launch_y=-0.58):
    """Rising shell: one small light with a short trail, flying up
    from near the deck/water to the burst centre, arriving exactly
    when the flower bursts.  Trail points lag behind the head.
    Tone encodes rise duration + lag for finish() brightness."""
    n = 12
    lag = np.linspace(0.0, 0.12, n)
    launch = np.tile(np.array([centre[0] - 0.07, launch_y,
                               centre[2]]), (n, 1))
    launch[:, 0] += np.linspace(0, -0.012, n)
    cloud.add(colour, centre, launch,
              np.tile([0.06, 1.0, 0.0], (n, 1)), lag, 0.0,
              np.linspace(0.046, 0.016, n), start,
              3.0 + rise + lag * 0.01, burst=False, rise=rise)


def add_flower(cloud, rng, cx, cy, r, primary, secondary, start, z):
    """One peony: many wavering radial filaments, two-tone core."""
    rays = int(46 + 64 * r)
    steps = 20
    ang = np.linspace(0, 2 * np.pi, rays, endpoint=False) \
        + rng.uniform(-0.03, 0.03, rays)
    ray_len = rng.uniform(0.80, 1.0, rays)       # ragged rim, no rings
    phase = rng.uniform(0, 6.28, rays)
    frac = np.linspace(0.07, 1.0, steps) ** 0.94
    A, F = np.meshgrid(ang, frac, indexing="ij")
    L = np.repeat(ray_len, steps)
    A = A.ravel() + 0.035 * np.sin(F.ravel() * 5
                                   + np.repeat(phase, steps)) * F.ravel()
    F = np.clip(F.ravel() + rng.normal(0, 0.030, rays * steps), 0, 1.02)
    reach = r * L * F
    offset = np.stack([np.cos(A) * reach, np.sin(A) * reach * 0.97,
                       rng.normal(0, 0.012, len(A))], -1)
    tangent = np.stack([np.cos(A), np.sin(A), np.zeros(len(A))], -1)
    size = (0.019 + 0.008 * F) * (0.85 + 0.35 * r)
    tone = np.clip(0.30 + 0.60 * F + rng.normal(0, 0.07, len(F)),
                   0.16, 0.98)
    inner = F < 0.22
    for colour, mask in ((primary, ~inner), (secondary, inner)):
        cloud.add(colour, (cx, cy, z), offset[mask], tangent[mask],
                  F[mask], 0.07 * r, size[mask], start, tone[mask],
                  grav=0.016 + 0.014 * r)
    reflection(cloud, rng, primary, secondary, cx, cy, offset, tangent,
               F, inner, size, start)
    add_riser(cloud, "gold", (cx, cy, z), start, rise=0.9)


def senrin_layout(rng):
    """Senrin blooms packed over the upper sky, clear of the pylon.

    The pylon column (x ~0.49) is left dark from y 0.2 to 1.9 so the
    twisted silhouette reads against night sky; blooms crowd the
    left two-thirds, the top edge and the right shoulder instead.
    """
    blooms = [
        # (cx, cy, r, start, z) -- big blooms first
        (-0.88, 1.72, 0.52, 5.2, -0.55),
        (-0.10, 2.02, 0.48, 5.7, -0.60),
        (1.02, 1.95, 0.50, 6.2, -0.55),
        (-1.05, 0.95, 0.46, 6.7, -0.50),
        (1.12, 1.15, 0.44, 7.2, -0.50),
        (-0.38, 1.28, 0.44, 7.7, -0.58),
        # mediums filling the gaps
        (-1.28, 2.18, 0.34, 6.0, -0.65),
        (0.42, 2.28, 0.34, 6.6, -0.65),
        (-1.32, 1.42, 0.32, 7.1, -0.60),
        (0.02, 0.72, 0.34, 7.8, -0.55),
        (-0.72, 0.38, 0.32, 8.2, -0.50),
        (1.30, 0.55, 0.30, 8.6, -0.50),
        # second wave refreshing the finale
        (-0.55, 2.22, 0.30, 11.8, -0.45),
        (0.95, 1.55, 0.28, 12.3, -0.45),
        (-1.18, 0.55, 0.28, 12.8, -0.45),
    ]
    return [(cx + rng.uniform(-0.04, 0.04), cy + rng.uniform(-0.03, 0.03),
             r, start, z) for cx, cy, r, start, z in blooms]


def add_willow(cloud, rng):
    """Silver brocade high left, drooping filaments, gold heart."""
    cx, cy, rx = -0.52, 1.86, 0.62
    rays, steps = 150, 24
    ang = np.linspace(0, 2 * np.pi, rays, endpoint=False)
    ray_len = rng.uniform(0.84, 1.0, rays)
    phase = rng.uniform(0, 6.28, rays)
    frac = np.linspace(0.05, 1.0, steps) ** 0.95
    A, F = np.meshgrid(ang, frac, indexing="ij")
    A = A.ravel() + 0.03 * np.sin(F.ravel() * 4
                                  + np.repeat(phase, steps)) * F.ravel()
    F = np.clip(F.ravel() + rng.normal(0, 0.007, rays * steps), 0, 1.02)
    L = np.repeat(ray_len, steps)
    ry = np.where(np.sin(A) > 0, 0.52, 0.38)
    offset = np.stack([np.cos(A) * rx * L * F, np.sin(A) * ry * L * F,
                       rng.normal(0, 0.015, len(A))], -1)
    tangent = np.stack([np.cos(A) * rx, np.sin(A) * ry,
                        np.zeros(len(A))], -1)
    size = 0.018 + 0.009 * F
    tone = 0.34 + 0.60 * F
    droop_ray = 0.30 * (0.30 + 0.70 * np.abs(np.cos(ang)))
    for k in range(rays):
        m = slice(k * steps, (k + 1) * steps)
        cloud.add("willow", (cx, cy, -0.42), offset[m], tangent[m],
                  F[m], float(droop_ray[k]), size[m], 9.3, tone[m],
                  grav=0.035)
    inner = F < 0.15
    cloud.add("gold", (cx, cy, -0.40), offset[inner] * 0.9,
              tangent[inner], F[inner], 0.05, size[inner], 9.35,
              tone[inner], grav=0.030)
    reflection(cloud, rng, "willow", "gold", cx, cy, offset, tangent,
               F, inner, size, 9.3)
    add_riser(cloud, "willow", (cx, cy, -0.10), 9.3, rise=1.1)


def _blade(y_pts, cx_pts, cz_pts, rx_pts, rz_pts, twist0, twist1,
           nu=72, sides=14):
    """One palm blade of the inverted-Y pylon: elliptical sections
    whose centreline arcs and whose section twists with height."""
    y = np.linspace(y_pts[0], y_pts[-1], nu)
    k = (y - y[0]) / (y[-1] - y[0])
    def smooth(v, passes=3):
        kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0
        for _ in range(passes):
            v = np.convolve(np.pad(v, 2, mode="edge"), kernel,
                            mode="valid")
        return v
    cx = smooth(np.interp(y, y_pts, cx_pts))
    cz = smooth(np.interp(y, y_pts, cz_pts))
    rx = smooth(np.interp(y, y_pts, rx_pts))
    rz = smooth(np.interp(y, y_pts, rz_pts))
    twist = lerp(twist0, twist1, k ** 1.1)
    a = np.linspace(0, 2 * np.pi, sides)[None, :] + twist[:, None]
    pos = np.stack([cx[:, None] + np.cos(a) * rx[:, None],
                    np.broadcast_to(y[:, None], (nu, sides)),
                    cz[:, None] + np.sin(a) * rz[:, None]], -1)
    return pos


def inverted_y_tower():
    """Danjiang pylon: two palms pressed together, inverted Y.

    Below the deck the tower splits into two curved palm blades --
    a bright front blade and a darker back blade -- bowing outward
    (convex) and narrowing to a waist at deck level, the deck
    passing between them.  Above the deck the two sides turn
    concave and merge into one tapering spire, the hands joined.
    Returns (sheets, borns): front blade, back blade, spire, base.
    """
    # front palm: base forward, waist at deck, merging up to spire
    front = _blade(
        [-1.94, -1.78, -1.60, -1.38, -1.12, -0.86, -0.56, -0.28, 0.10],
        [0.348, 0.348, 0.350, 0.345, 0.350, 0.375, 0.420, 0.460, 0.488],
        [0.40, 0.40, 0.40, 0.40, 0.39, 0.38, 0.37, 0.30, 0.20],
        [0.070, 0.068, 0.066, 0.060, 0.052, 0.046, 0.043, 0.038, 0.028],
        [0.104, 0.101, 0.098, 0.090, 0.080, 0.072, 0.066, 0.060, 0.048],
        -0.55, 0.15)
    # back palm: mirrored arc behind the deck, darker
    back = _blade(
        [-1.94, -1.78, -1.60, -1.38, -1.12, -0.86, -0.56, -0.28, 0.10],
        [0.637, 0.636, 0.635, 0.640, 0.635, 0.615, 0.575, 0.535, 0.498],
        [-0.06, -0.06, -0.06, -0.06, -0.05, -0.04, -0.03, 0.04, 0.13],
        [0.067, 0.065, 0.063, 0.058, 0.050, 0.045, 0.042, 0.037, 0.027],
        [0.100, 0.097, 0.094, 0.086, 0.078, 0.070, 0.064, 0.058, 0.046],
        0.55, -0.10)
    # joined hands: single spire, concave sides tapering to a tip
    spire = _blade(
        [-0.30, 0.10, 0.55, 1.00, 1.40, 1.78],
        [0.492, 0.492, 0.492, 0.492, 0.492, 0.492],
        [0.17, 0.17, 0.17, 0.17, 0.17, 0.17],
        [0.058, 0.050, 0.040, 0.029, 0.018, 0.005],
        [0.098, 0.088, 0.072, 0.054, 0.034, 0.008],
        -0.25, 0.55)
    sheets = [front, back, spire]
    borns = []
    for sheet in sheets:
        yy = sheet[:, 0, 1]
        borns.append(0.7 + 1.5 * np.clip((yy + 1.94) / 3.72, 0, 1))
    return sheets, borns


def build_bridge():
    """Deck arc, twisted pylon, cable fan, piers, mountain, river.

    Births stage the build: deck grows far to near (0.1-1.4s),
    pylon rises (0.7-2.2s), cables appear in sequence (1.8-3.4s),
    lamps light last (3.6-4.5s).
    """
    geo, births = {}, {}

    tower_sheets, tower_borns = inverted_y_tower()
    sheets, born = list(tower_sheets), list(tower_borns)
    nu = 40
    for s, rad in ((0.16, 0.026), (0.28, 0.030), (0.92, 0.040)):                 # slim piers
        p = deck_point(np.array([s]))[0]
        yp = np.linspace(-1.72, p[1] - 0.03, nu)
        sheets.append(tube(np.stack(
            [np.full(nu, p[0]), yp, np.full(nu, p[2])], -1), rad,
            sides=10))
        born.append(0.4 + 1.6 * s + np.zeros(nu))
    # elliptical base sunk deep: the river sheet crosses z=0.17 at
    # y~-1.90, so only the top cap of the base breaks the surface
    base = _blade([-2.02, -1.94, -1.86],
                  [0.492, 0.492, 0.492], [0.17, 0.17, 0.17],
                  [0.158, 0.150, 0.134], [0.214, 0.205, 0.186],
                  0.0, 0.0, nu=nu, sides=10)
    sheets.append(base)
    born.append(0.5 + np.zeros(nu))
    # resample piers to the tower's (72, 14) sheet shape
    fixed = [sheets[0]]
    for s in sheets[1:]:
        idx = np.linspace(0, len(s) - 1, 72).round().astype(int)
        ring = np.linspace(0, s.shape[1] - 1, 14).round().astype(int)
        fixed.append(s[idx][:, ring])
    geo["tower"] = np.stack(fixed)
    births["tower"] = np.stack(
        [np.broadcast_to(b[:, None], (72, 14)) if len(b) == 72
         else np.broadcast_to(
             np.interp(np.linspace(0, 1, 72),
                       np.linspace(0, 1, len(b)), b)[:, None],
             (72, 14)) for b in born])

    s = np.linspace(0, 1, 120)
    centre = deck_point(s)
    normal = deck_normal(s)                         # arc front edge
    half = lerp(0.050, 0.240, s)                   # perspective width
    w = np.linspace(-1, 1, 8)
    top = centre[:, None] \
        + normal[:, None] * (half[:, None] * w[None])[..., None] \
        + np.stack([np.zeros((120, 8)),
                    np.broadcast_to(0.004 * (1 - w[None] ** 2),
                                    (120, 8)),
                    np.zeros((120, 8))], -1)
    v = np.linspace(0, 1, 8)
    thick = lerp(0.030, 0.058, s)
    fascia = centre[:, None] \
        + normal[:, None] * half[:, None, None] \
        + np.stack([np.zeros((120, 8)),
                    -thick[:, None] * (1 - v[None]),
                    np.zeros((120, 8))], -1)
    geo["deck"] = np.stack([top, fascia])
    grow = 0.1 + 1.3 * s
    births["deck"] = np.broadcast_to(grow[:, None], (2, 120, 8)).copy()

    cables, cable_born = [], []
    anchors = []
    for ss in np.linspace(0.10, 0.60, 14):         # long left span
        p = deck_point(np.array([ss]))[0]
        ay = lerp(1.62, 0.18, ((ss - 0.10) / 0.50) ** 0.9)
        anchors.append((p, ay))
    for ss in np.linspace(0.71, 0.97, 8):          # short right span
        p = deck_point(np.array([ss]))[0]
        ay = lerp(0.55, 1.50, ((ss - 0.71) / 0.26) ** 0.9)
        anchors.append((p, ay))
    for i, (foot, ay) in enumerate(anchors):
        kk = (ay + 1.62) / 3.42
        top_p = np.array([TOWER_X, ay, 0.17])
        cables.append(tube(lerp(top_p, foot + [0, 0.02, 0],
                                np.linspace(0, 1, 36)[:, None]),
                           0.0062, sides=6))
        cable_born.append(1.8 + 1.6 * i / (len(anchors) - 1))
    geo["cables"] = np.stack(cables)
    births["cables"] = np.broadcast_to(
        np.array(cable_born)[:, None, None],
        (len(cables), 36, 6)).copy()

    mx = np.linspace(-1.85, 0.45, 90)              # Guanyin Mountain
    ridge = -0.55 + 0.95 * np.exp(-((mx + 1.05) / 0.85) ** 2) \
        + 0.10 * np.sin(mx * 4.1)
    mv = np.linspace(0, 1, 12)
    mountain = np.stack([np.broadcast_to(mx[:, None], (90, 12)),
                         lerp(-0.85, ridge[:, None], mv[None]),
                         np.full((90, 12), -1.35)], -1)
    geo["mountain"] = mountain[None]
    births["mountain"] = np.full((1, 90, 12), -3.0)

    rx = np.linspace(-1.85, 1.85, 110)
    ry = np.linspace(-2.68, WATER_Y, 34)
    RX, RY = np.meshgrid(rx, ry, indexing="ij")
    geo["river"] = np.stack(
        [RX, RY, river_z(RY) + 0.01 * np.sin(RX * 6 + RY * 9)],
        -1)[None]
    births["river"] = np.full((1, 110, 34), -3.0)
    return geo, births


def deck_lamps(rng):
    """Bridge lamps lighting last along the deck edge, shore lights."""
    s = np.linspace(0.01, 0.99, 44)
    p = deck_point(s)
    pos = [p + deck_normal(s) * lerp(0.055, 0.245, s)[:, None]
           + np.stack([np.zeros(44), np.full(44, 0.035),
                       np.zeros(44)], -1)]
    born = [3.6 + 0.9 * s]
    size = [lerp(0.010, 0.018, s)]
    s2 = np.linspace(0, 1, 110)
    p2 = deck_point(s2)
    pos.append(p2 + deck_normal(s2) * lerp(0.055, 0.245, s2)[:, None]
               + np.stack([np.zeros(110), np.full(110, 0.008),
                           np.zeros(110)], -1))
    born.append(3.5 + 0.9 * s2)
    size.append(lerp(0.008, 0.014, s2))
    wx = rng.uniform(-1.75, -0.15, 60)             # far shore lights
    wy = rng.uniform(-0.60, -0.47, 60)
    pos.append(np.stack([wx, wy, np.full(60, -1.15)], -1))
    born.append(np.full(60, 0.4))
    size.append(rng.uniform(0.009, 0.014, 60))
    return (np.concatenate(pos), np.concatenate(born),
            np.concatenate(size))


def spark_envelope(age, end, tone):
    """Brightness over a spark's life: flash, burn, fade out.

    age is seconds since the burst (negative before it: invisible).
    Outer sparks (higher tone) live a little longer.
    """
    end = end * (0.88 + 0.24 * tone)
    return smooth(0.0, 0.05, age) * (1 - smooth(end * 0.52, end, age))


def point_sheets(pos, tangent, size):
    """Tiny sheets; glyph runs across the tangent, so feed the
    perpendicular to lay dashes along the filament."""
    half = (size / 2)[:, None]
    across = np.stack([-tangent[:, 1], tangent[:, 0],
                       np.zeros(len(pos))], -1)
    row = np.stack([pos - across * half, pos + across * half],
                   1)[:, :, None]
    return row + np.stack([-tangent * half, tangent * half],
                          1)[:, None]


class TamsuiVertical(Episode):
    title = "tamsui_vertical"
    duration = 15.0
    width, height = 1080, 1920
    fov = 30.0
    rest_time = 11.2
    drift_share = 0.0
    fill, glow, halo = 0.06, 0.24, 0.95
    sparkle = 0.7
    parts = [Part("mountain", "mountain", glyph=0.026, density=0.95,
                  lift=0.55),
             Part("river", "river", glyph=0.024, density=0.55,
                  lift=0.45),
             Part("tower", "bridge", glyph=0.017, density=1.15,
                  lift=0.85),
             Part("deck", "deck", glyph=0.019, density=1.1, lift=0.85),
             Part("cables", "cable", glyph=0.011, density=1.2,
                  thin=True, lift=0.95),
             Part("lamps", "warm", single=True, chars="█", lift=1.2),
             Part("willow", "willow", single=True, chars="==--*",
                  lift=1.5),
             Part("red", "red", single=True, chars="==--*", lift=1.5),
             Part("gold", "gold", single=True, chars="==--*", lift=1.5),
             Part("pink", "pink", single=True, chars="==--*", lift=1.5),
             Part("green", "green", single=True, chars="==--*",
                  lift=1.5),
             Part("cyan", "cyan", single=True, chars="==--*", lift=1.5),
             Part("violet", "violet", single=True, chars="==--*",
                  lift=1.5)]
    palette = {
        "bridge": ((0.02, 0.05, 0.08), (0.16, 0.38, 0.48),
                   (0.84, 0.95, 0.99)),
        "cable": ((0.03, 0.06, 0.09), (0.34, 0.58, 0.69),
                  (0.96, 0.99, 1.00)),
        "deck": ((0.01, 0.03, 0.06), (0.10, 0.27, 0.37),
                 (0.62, 0.83, 0.90)),
        "river": ((0.00, 0.02, 0.07), (0.03, 0.17, 0.37),
                  (0.34, 0.58, 0.84)),
        "mountain": ((0.00, 0.01, 0.03), (0.02, 0.06, 0.10),
                     (0.11, 0.21, 0.29)),
        "warm": ((0.25, 0.12, 0.00), (1.00, 0.62, 0.16),
                 (1.00, 0.88, 0.55)),
        "willow": ((0.42, 0.34, 0.18), (0.96, 0.84, 0.56),
                   (1.00, 1.00, 0.97)),
        "red": ((0.34, 0.02, 0.03), (1.00, 0.10, 0.14),
                (1.00, 0.58, 0.48)),
        "gold": ((0.36, 0.16, 0.00), (1.00, 0.52, 0.06),
                 (1.00, 0.88, 0.42)),
        "pink": ((0.34, 0.03, 0.18), (1.00, 0.22, 0.62),
                 (1.00, 0.72, 0.92)),
        "green": ((0.02, 0.30, 0.10), (0.12, 0.95, 0.38),
                  (0.68, 1.00, 0.78)),
        "cyan": ((0.00, 0.22, 0.34), (0.06, 0.76, 1.00),
                 (0.62, 0.96, 1.00)),
        "violet": ((0.16, 0.05, 0.36), (0.48, 0.24, 1.00),
                   (0.84, 0.70, 1.00)),
    }
    lights = Lights(key=(-0.45, 0.85, 0.75), ambient=0.42, rim=0.5)
    light_target = (0.0, 0.0, 0.0)

    def setup(self):
        if getattr(self, "ready", False):
            return
        self.ready = True
        rng = np.random.default_rng(2028)
        self.geo, self.geo_births = build_bridge()
        self.lamp_pos, self.lamp_born, self.lamp_size = deck_lamps(rng)
        cloud = Cloud()
        for i, (cx, cy, r, start, z) in enumerate(senrin_layout(rng)):
            primary, secondary = PAIRS[i % len(PAIRS)]
            add_flower(cloud, rng, cx, cy, r, primary, secondary,
                       start, z)
        add_willow(cloud, rng)
        self.cloud = cloud.build()
        self.part_index = {p.name: i for i, p in enumerate(self.parts)}

    def cues(self):
        return [Cue(0.0, build_bridge, "building danjiang bridge"),
                Cue(2.6, deck_lamps, "cables and lamps lighting"),
                Cue(5.2, senrin_layout, "senrin blooms opening"),
                Cue(7.5, sampling.lay_text, "typesetting filaments"),
                Cue(9.3, add_willow, "silver willow brocade"),
                Cue(12.4, add_flower, "second wave refreshing"),
                Cue(14.0, renderer.Studio.render_frame, "rendering")]

    def cloud_pose(self, data, t):
        # Sparks burst from the centre: fast launch, drag braking
        # (full radius in ~0.8s), then gravity droop.  Each point's
        # offset is its own velocity, so points fly outward as
        # individual lights -- no pre-laid disc slowly scaling up.
        age = np.maximum(t - data["start"], 0.0)
        expand = (1 - np.exp(-3.1 * age)) + 0.022 * age
        pos = data["centre"] + data["offset"] * np.where(
            data["burst"], expand, 1.0)[:, None]
        pos[:, 1] -= data["grav"] * age ** 2 \
            * (0.35 + 0.65 * data["frac"]) * smooth(0.12, 0.85, age)
        pos[:, 0] += np.where(
            data["refl"],
            0.020 * np.sin(2.8 * t + pos[:, 1] * 9 + pos[:, 0] * 2)
            * smooth(0.0, 0.4, t - data["start"]),
            0.0)
        tangent = data["tangent"].copy()
        tangent[:, 1] -= 2.2 * data["grav"] * age   # trails bend down
        rise = data["rise"] > 0
        if rise.any():
            # u: 0 at launch, 1 at burst; fast launch, easing to
            # the apex.  Trail points lag (frac) behind the head.
            u = np.clip((t - (data["start"][rise]
                              - data["rise"][rise]))
                        / data["rise"][rise] - data["frac"][rise],
                        0.0, 1.0)
            e = 1.0 - (1.0 - u) ** 2.2
            launch = data["offset"][rise]
            pos[rise] = launch + (data["centre"][rise] - launch) \
                * e[:, None]
            pos[rise, 0] += 0.05 * np.sin(np.pi * e)  # slight arc
            tangent[rise] = np.array([0.06, 1.0, 0.0])
        return point_sheets(pos, unit(tangent), data["size"])

    def pose(self, t):
        self.setup()
        pose = dict(self.geo)
        pose["lamps"] = point_sheets(
            self.lamp_pos, np.tile([1.0, 0.0, 0.0],
                                   (len(self.lamp_pos), 1)),
            self.lamp_size)
        for colour in COLOURS + ("willow",):
            pose[colour] = self.cloud_pose(self.cloud[colour], t)
        return pose

    def births(self):
        self.setup()
        births = dict(self.geo_births)
        births["lamps"] = np.broadcast_to(
            self.lamp_born[:, None, None],
            (len(self.lamp_born), 2, 2)).copy()
        for colour in COLOURS + ("willow",):
            data = self.cloud[colour]
            born = data["start"] - 1.25   # see finish(): age-1.25
            born = np.where(data["rise"] > 0,
                            data["start"] - data["rise"] - 1.35,
                            born)
            births[colour] = np.broadcast_to(
                born[:, None, None], (len(born), 2, 2)).copy()
        return births

    def tones(self):
        self.setup()
        rng = np.random.default_rng(12)
        tones = {}
        for name, sheet in self.geo.items():
            shape = sheet.shape[:3]
            u = np.linspace(0, 1, shape[1])[None, :, None]
            v = np.linspace(0, 1, shape[2])[None, None, :]
            if name == "mountain":
                base = 0.10 + 0.20 * v
            elif name == "river":
                base = 0.03 + 0.16 * v
            elif name == "tower":
                # cylindrical shading on the twisted section: the
                # lit face (left-front) is bright, the right falls
                # into shade, so the arc reads as a solid volume
                twist = lerp(-0.85, 0.55, u ** 1.1)
                ang = 2 * np.pi * v + twist
                lit = np.maximum(np.cos(ang) * -0.55
                                 + np.sin(ang) * 0.84, 0.0)
                base = 0.14 + 0.78 * lit ** 1.25 + 0.10 * u
                if shape[0] > 6:
                    # sheet order: front palm, back palm, spire,
                    # piers x3, base -- back palm in shade so the
                    # two hands read as separate volumes
                    shade = np.array([1.0, 0.52, 1.0, 0.8, 0.8,
                                      0.85, 0.72])[:, None, None]
                    base = base * shade
                # palms and base sink into the river: fade the
                # submerged part so only a cap breaks the surface
                yy = sheet[:, :, :, 1]
                base = base * (0.18 + 0.82 * smooth(-1.98, -1.76, yy))
            elif name == "cables":
                # near (right) cables brighter than far ones: depth
                depth = np.linspace(0.45, 0.95, shape[0])[:, None, None]
                base = depth + 0.0 * u + 0.0 * v
            else:                                    # deck
                base = np.zeros(shape)
                base[0] = 0.58 + 0.26 * v[0]        # lit top plate
                base[1] = 0.20 + 0.30 * v[0]        # shaded side
            tones[name] = np.clip(
                base + rng.uniform(-0.07, 0.07, shape), 0, 1)
        lamp_tone = np.concatenate([
            rng.uniform(0.6, 1.0, 154), rng.uniform(0.05, 0.2, 60)])
        tones["lamps"] = np.broadcast_to(
            lamp_tone[:, None, None], (len(lamp_tone), 2, 2)).copy()
        for colour in COLOURS + ("willow",):
            data = self.cloud[colour]
            tones[colour] = np.broadcast_to(
                data["tone"][:, None, None],
                (len(data["tone"]), 2, 2)).copy()
        return tones

    def tint(self, t, tone, text):
        self.text_birth, self.text_part, self.text_tone = \
            text.birth, text.part, tone
        return np.where(tone > 2.5, 0.95, tone)

    def finish(self, t, gain, loose):
        gain, loose = gain.copy(), loose.copy()
        part, birth, tone = self.text_part, self.text_birth, \
            self.text_tone
        age = t - birth
        refl = tone < 0.15
        burst_age = age - 1.25   # births lead the burst (see births)
        riser = tone > 2.5
        if riser.any():
            # tone = 3 + rise_duration + lag*0.01 (see add_riser)
            rd = np.floor((tone[riser] - 3.0) * 10) / 10
            lag = ((tone[riser] - 3.0) - rd) * 100
            a = burst_age[riser] - rd - 0.10  # born rd+1.35 early
            on = smooth(-rd - 0.02, -rd + 0.10, a) \
                * (1 - smooth(-0.03, 0.06, a))
            gain[riser] = 4.2 * on * (1 - 2.6 * lag) \
                * (0.82 + 0.30 * np.sin(31 * a + birth[riser] * 47))
            loose[riser] = 1.0
        for colour in COLOURS:
            mask = (part == self.part_index[colour]) & ~refl & ~riser
            a = burst_age[mask]
            gain[mask] = 2.35 * spark_envelope(a, 4.0, tone[mask]) * (
                1.22 - 0.42 * smooth(0.0, 1.2, a)) * (
                0.90 + 0.20 * np.sin(13 * a + birth[mask] * 29)
                + 0.22 * smooth(2.0, 3.6, a)
                * np.sin(23 * a + birth[mask] * 41))
            loose[mask] = 1.0
            mask = (part == self.part_index[colour]) & refl
            gain[mask] = 0.85 * spark_envelope(
                burst_age[mask], 4.0, tone[mask]) * (
                0.82 + 0.26 * np.sin(2.6 * t + birth[mask] * 17))
            loose[mask] = 1.0
        mask = (part == self.part_index["willow"]) & ~refl & ~riser
        a = burst_age[mask]
        gain[mask] = 2.65 * spark_envelope(a, 5.4, tone[mask]) * (
            1.20 - 0.40 * smooth(0.0, 1.4, a)) * (
            0.90 + 0.20 * np.sin(11 * a + birth[mask] * 23)
            + 0.22 * smooth(3.0, 5.0, a)
            * np.sin(21 * a + birth[mask] * 37))
        loose[mask] = 1.0
        mask = (part == self.part_index["willow"]) & refl
        gain[mask] = 1.30 * spark_envelope(
            burst_age[mask], 5.4, tone[mask]) * (
            0.84 + 0.24 * np.sin(2.4 * t + birth[mask] * 19))
        loose[mask] = 1.0
        mask = part == self.part_index["lamps"]
        gain[mask] = 1.15 + 0.16 * np.sin(1.7 * t + birth[mask] * 23)
        settle = smooth(4.8, 6.6, t)
        for name in ("tower", "deck", "cables"):
            mask = part == self.part_index[name]
            gain[mask] *= lerp(1.7, 1.0, settle)
        for name in ("river", "mountain"):
            mask = part == self.part_index[name]
            gain[mask] *= lerp(0.30, 1.0, settle)
        mask = (part == self.part_index["lamps"]) & (tone < 0.3)
        gain[mask] *= settle
        return gain, loose

    def camera(self, t):
        pull = smooth(4.6, 6.6, t)
        dist = lerp(10.2, 10.9, pull)
        aim = np.array([lerp(0.10, 0.0, pull),
                        lerp(-0.10, -0.05, pull), 0.0])
        turn = lerp(0.16, 0.12, pull)
        way = unit(np.array([np.sin(turn), 0.20, np.cos(turn)]))
        return aim + way * dist, aim, 0.0
