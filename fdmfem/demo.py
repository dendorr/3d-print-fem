"""Synthetic anchor lug for the built-in study. Dimensions are in mm, printed as modelled (+Z up).

A 68 x 32 x 8 base with two counterbored screw holes, a tapered ear with a 10 mm pin hole (axis Y),
filleted where it meets the base and braced by one rib on each side. No face overhangs.
"""
import struct

import numpy as np

LENGTH, WIDTH, BASE, CORNER = 68., 32., 8., 8.
EAR_T, EAR_ROOT, EYE_R, EYE_Z, FILLET = 10., 14., 11., 40., 6.  # ear thickness and half width at the base
PIN_R = 5.
SCREW_X, BORE_R, SEAT_R, SEAT_DEPTH = 26., 2.25, 4.5, 4.        # M4 socket head
RIB_T, RIB_W, RIB_H = 4., 8., 16.
_STL = [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")]


def _arc(cx, cy, r, start, stop, n):
    a = np.radians(np.linspace(start, stop, n + 1))
    return np.column_stack((cx + r * np.cos(a), cy + r * np.sin(a)))


def _circle(cx, cy, r, n=48):
    return _arc(cx, cy, r, 0, 360 * (n - 1) / n, n - 1)


def _lift(points, axis, value):
    """2-D points -> 3-D with coordinate `axis` set to `value`."""
    return np.insert(points, axis, value, axis=1)


def _turn(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def _ear_clip(P, loops):
    """Triangles of a polygon with holes: loops are index arrays into P (2-D), the outline first."""
    def signed(loop):
        x, y = P[loop].T
        return x @ np.roll(y, -1) - y @ np.roll(x, -1)

    outline = list(loops[0]) if signed(loops[0]) > 0 else list(loops[0])[::-1]
    holes = [list(h) if signed(h) < 0 else list(h)[::-1] for h in loops[1:]]

    def opens_to(loop, i, q):  # the segment from loop[i] to q leaves towards the material
        a, v, b = P[loop[i - 1]], P[loop[i]], P[loop[(i + 1) % len(loop)]]
        left, right = _turn(a, v, q) > 0, _turn(v, b, q) > 0
        return left and right if _turn(a, v, b) > 0 else left or right

    while holes:  # cut a two-way bridge to each hole, shortest visible segment first
        hole = holes.pop()
        edges = np.array([(loop[i - 1], loop[i]) for loop in (outline, hole, *holes) for i in range(len(loop))])
        C, D = P[edges[:, 0]], P[edges[:, 1]]
        span = np.linalg.norm(P[outline][:, None] - P[hole][None], axis=2)
        for i, j in zip(*np.unravel_index(np.argsort(span, axis=None), span.shape)):
            p, q = P[outline[i]], P[hole[j]]
            if not (opens_to(outline, i, q) and opens_to(hole, j, p)):
                continue
            side = _turn(p, q, C), _turn(p, q, D)
            crossing = (side[0] * side[1] < 0) & (_turn(C, D, p) * _turn(C, D, q) < 0)
            through = (np.abs(side[0]) < 1e-9) & (((C - p) * (C - q)).sum(1) < -1e-9)
            if not (crossing | through).any():
                outline[i + 1:i + 1] = hole[j:] + hole[:j + 1] + [outline[i]]
                break
        else:
            raise ValueError("Cannot connect a hole to the face outline")

    triangles, i, stalled = [], 0, 0
    while len(outline) > 3:
        a, b, c = outline[i - 1], outline[i], outline[(i + 1) % len(outline)]
        if _turn(P[a], P[b], P[c]) > 1e-9:
            Q = P[outline]
            corner = np.any([np.all(np.abs(Q - P[k]) < 1e-9, axis=1) for k in (a, b, c)], axis=0)
            inside = (_turn(P[a], P[b], Q) > -1e-9) & (_turn(P[b], P[c], Q) > -1e-9) & (_turn(P[c], P[a], Q) > -1e-9)
            if not (inside & ~corner).any():
                triangles.append((a, b, c))
                del outline[i]
                i, stalled = i % len(outline), 0
                continue
        i, stalled = (i + 1) % len(outline), stalled + 1
        if stalled > len(outline):
            raise ValueError("Face outline cannot be triangulated")
    triangles.append(tuple(outline))
    return np.array(triangles)


def _face(normal, outline, *holes):
    """Flat face with holes, all loops 3-D, wound so that its normal is `normal`."""
    loops = (outline, *holes)
    points = np.concatenate(loops)
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    u = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
    u /= np.linalg.norm(u)
    ends = np.cumsum([len(loop) for loop in loops])
    order = [np.arange(end - len(loop), end) for loop, end in zip(loops, ends)]
    return points[_ear_clip(np.column_stack((points @ u, points @ np.cross(n, u))), order)]


def _strip(a, b, closed=True):
    """Quads between two polylines of equal length; the normal is (a[i+1] - a[i]) x (b[i] - a[i])."""
    i = np.arange(len(a) if closed else len(a) - 1)
    j = (i + 1) % len(a)
    return np.concatenate((np.stack((a[i], a[j], b[j]), 1), np.stack((a[i], b[j], b[i]), 1)))


def _ear_profile():
    """(x, z) of the ear outline from the right root over the eye to the left root, with the root fillets."""
    root, eye = np.array([EAR_ROOT, BASE]), np.array([0., EYE_Z])
    d = root - eye
    tilt = np.arctan2(d[1], d[0]) + np.arccos(EYE_R / np.linalg.norm(d))  # normal of the tangent flank
    touch = eye + EYE_R * np.array([np.cos(tilt), np.sin(tilt)])
    up = (touch - root) / np.linalg.norm(touch - root)
    reach = FILLET / np.tan(np.arccos(up[0]) / 2)
    xr = EAR_ROOT + reach
    stop = root + reach * up - (xr, BASE + FILLET)
    fillet = _arc(xr, BASE + FILLET, FILLET, 270, np.degrees(np.arctan2(stop[1], stop[0])) % 360, 10)
    tilt = np.degrees(tilt)
    half = np.concatenate((fillet, _arc(0, EYE_Z, EYE_R, tilt, 90, 20)[:-1]))
    return np.concatenate((half, [[0., EYE_Z + EYE_R]], half[::-1] * (-1, 1))), xr


def _triangles():
    a, b = LENGTH / 2 - CORNER, WIDTH / 2 - CORNER
    plate = np.concatenate([_arc(x, y, CORNER, q, q + 90, 12)
                            for x, y, q in ((a, b, 0), (-a, b, 90), (-a, -b, 180), (a, -b, 270))])
    t, w, rib = EAR_T / 2, RIB_T / 2, EAR_T / 2 + RIB_W
    profile, xr = _ear_profile()
    foot = np.array([(-xr, -t), (-w, -t), (-w, -rib), (w, -rib), (w, -t), (xr, -t),
                     (xr, t), (w, t), (w, rib), (-w, rib), (-w, t), (-xr, t)])
    floor = BASE - SEAT_DEPTH
    screws = [(x, 0.) for x in (-SCREW_X, SCREW_X)]
    parts = [
        _face((0, 0, -1), _lift(plate, 2, 0.), *[_lift(_circle(x, y, BORE_R), 2, 0.) for x, y in screws]),
        _face((0, 0, 1), _lift(plate, 2, BASE), _lift(foot, 2, BASE),
              *[_lift(_circle(x, y, SEAT_R), 2, BASE) for x, y in screws]),
        _strip(_lift(plate, 2, 0.), _lift(plate, 2, BASE)),
    ]
    for x, y in screws:
        bore, seat = _circle(x, y, BORE_R), _circle(x, y, SEAT_R)
        parts += [_strip(_lift(seat, 2, BASE), _lift(seat, 2, floor)),
                  _strip(_lift(seat, 2, floor), _lift(bore, 2, floor)),
                  _strip(_lift(bore, 2, floor), _lift(bore, 2, 0.))]

    notch = np.array([(w, BASE), (w, BASE + RIB_H), (-w, BASE + RIB_H), (-w, BASE)])
    outline = np.concatenate((notch, profile[::-1]))
    pin = _circle(0, EYE_Z, PIN_R)
    parts += [_face((0, s, 0), _lift(outline, 1, s * t), _lift(pin, 1, s * t)) for s in (-1, 1)]
    parts += [_strip(_lift(profile, 1, t), _lift(profile, 1, -t), closed=False),
              _strip(_lift(pin, 1, -t), _lift(pin, 1, t))]
    for s in (-1, 1):
        heel, toe, top = (s * t, BASE), (s * rib, BASE), (s * t, BASE + RIB_H)
        parts += [_face((x, 0, 0), _lift(np.array([heel, toe, top]), 0, x)) for x in (-w, w)]
        slope = np.array([(-w, *toe), (w, *toe), (w, *top), (-w, *top)])
        parts.append(_face((0, s * RIB_H, RIB_W), slope))
    return np.concatenate(parts)


def demo_stl() -> bytes:
    triangles = _triangles()
    records = np.zeros(len(triangles), dtype=_STL)
    records["vertices"] = triangles
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    records["normal"] = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    return bytes(80) + struct.pack("<I", len(triangles)) + records.tobytes()


def demo_request() -> dict:
    """The built-in study in the /api/analyze format; the caller fills in "model" with the uploaded token.

    Hole numbers are those of holes.find_holes on the demo mesh, as the upload response lists them.
    The load was chosen to leave a safety factor near 2 with PETG Basic, not the other way round.
    """
    from .holes import find_holes

    holes = find_holes(np.frombuffer(demo_stl()[84:], dtype=_STL)["vertices"].astype(float))
    screw = dict(head_diameter=None, clamp_length=None, head="one_sided", shank="radial")
    eye = next(i for i, hole in enumerate(holes) if not hole.seat_radius)
    return {
        "model": None,
        "printer": "Bambu Lab H2S 0.4 nozzle",
        "filament": "Bambu PETG Basic @BBL H2S",
        "process": "0.20mm Standard @BBL H2S",
        "target": 1.5,
        "custom": None,
        "build_direction": [0, 0, 1],
        "supports": [dict(type="screw", hole=i, **screw) for i, hole in enumerate(holes) if hole.seat_radius]
        + [dict(type="table", face="Z-", bonded=False)],
        "cases": [{"name": "Pull the pin at 45 degrees", "cycles": None, "R": 0,
                   "loads": [{"type": "hole", "hole": eye, "force_n": [100, 0, 100]}]}],
        "settings": {},
        "quality": "standard",
        "voxel_mm": None,
    }
