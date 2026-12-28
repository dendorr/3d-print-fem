"""Cylindrical holes, in any direction, of a tessellated part. Coordinates are those of the triangles (mm).

For each likely axis, the triangles whose normals are perpendicular to it are split into smooth patches.
A patch is a bore when it goes all the way round, its vertices lie on one circle and its normals point at
the axis (bosses and outer fillets point away; inner fillets and slots do not close a circle).
Needs at least 10 segments per circle. Countersinks (cones) are not reported as counterbores.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


@dataclass
class Hole:
    center: tuple       # middle of the bore, on its axis
    axis: tuple         # unit vector, towards the counterbore or the open end of a blind hole
    radius: float
    length: float       # bore only, without the counterbore
    seat_radius: float  # counterbore radius, 0 when there is none
    through: bool
    seat_depth: float = 0.0


def _mesh(triangles):
    """Weld vertices; return them with the non-degenerate faces, unit normals and areas."""
    points = np.asarray(triangles, float).reshape(-1, 3)
    low = points.min(0)
    quantum = max(1e-4, np.ptp(points, axis=0).max() / 1e6)
    q = np.round((points - low) / quantum).astype(np.int64)
    key = (q[:, 0] * 2_000_003 + q[:, 1]) * 2_000_003 + q[:, 2]
    _, first, vertex = np.unique(key, return_index=True, return_inverse=True)
    V, tri = points[first], vertex.reshape(-1, 3)
    n = np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]])
    size = np.linalg.norm(n, axis=1)
    good = size > 1e-10
    return V, tri[good], n[good] / size[good, None], size[good] / 2


def _directions(d, weight, minimum, most):
    """Frequent unit directions (sign ignored): mean of each 1-degree bin, heaviest first."""
    d, weight = np.vstack((d, -d)), np.concatenate((weight, weight))
    q = np.round(d / 0.02).astype(np.int64) + 60
    _, label = np.unique((q[:, 0] * 121 + q[:, 1]) * 121 + q[:, 2], return_inverse=True)
    total = np.bincount(label, weight)
    top = np.argsort(total)[::-1]
    top = top[total[top] >= minimum][:2 * most]
    mean = np.column_stack([np.bincount(label, d[:, i] * weight)[top] for i in range(3)])
    return mean / np.linalg.norm(mean, axis=1, keepdims=True)


def _perpendicular(a):
    u = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def _bores(V, tri, n, area, centroid, t1, t2, axis):
    """[point on the axis, axis, radius, start, end] of the concave full cylinders around `axis`."""
    side = np.abs(n @ axis) < 0.2
    link = side[t1] & side[t2]
    if link.sum() < 8:
        return []
    graph = sp.coo_matrix((np.ones(link.sum(), np.int8), (t1[link], t2[link])), shape=(len(tri),) * 2)
    count, label = connected_components(graph, directed=False)
    ids = np.flatnonzero(side)
    label = label[ids]

    def total(values):
        return np.bincount(label, values, count)

    size = np.bincount(label, minlength=count)
    patch_area = total(area[ids])
    resultant = np.column_stack([total(area[ids] * n[ids, i]) for i in range(3)])
    middle = np.column_stack([total(area[ids] * centroid[ids, i]) for i in range(3)])
    middle /= np.maximum(patch_area, 1e-30)[:, None]
    inward = total(area[ids] * (n[ids] * (centroid[ids] - middle[label])).sum(1))
    candidates = np.flatnonzero((size >= 12) & (np.linalg.norm(resultant, axis=1) < 0.35 * patch_area) & (inward < 0))
    order = np.argsort(label, kind="stable")
    start = np.concatenate(([0], np.cumsum(size)))
    out = []
    for c in candidates:
        sel = ids[order[start[c]:start[c + 1]]]
        a = np.linalg.eigh((n[sel] * area[sel, None]).T @ n[sel])[1][:, 0]
        if abs(a @ axis) < 0.99:
            continue
        a *= np.sign(a[np.argmax(np.abs(a))])
        u, v = _perpendicular(a)
        P = V[np.unique(tri[sel])]
        xy = np.column_stack((P @ u, P @ v))
        mean = xy.mean(0)
        xy -= mean
        cx, cy, _ = np.linalg.lstsq(np.column_stack((2 * xy, np.ones(len(xy)))), (xy**2).sum(1), rcond=None)[0]
        dx, dy = xy[:, 0] - cx, xy[:, 1] - cy
        distance = np.hypot(dx, dy)
        radius = float(np.quantile(distance, 0.25))  # rim fillet rings only sit further out
        deviation = np.abs(distance - radius)
        if np.quantile(deviation, 0.9) > 0.02 * radius + 0.01:
            continue
        # A band of a sphere or torus is neither on one circle nor has facets parallel to the axis.
        parallel = area[sel][np.abs(n[sel] @ a) < 0.02].sum() > 0.3 * area[sel].sum()
        if not parallel and deviation.max() > 0.002 * radius + 0.001:
            continue
        angle = np.sort(np.arctan2(dy, dx))
        if np.diff(angle, append=angle[0] + 2 * np.pi).max() > np.radians(70):
            continue
        point = (mean[0] + cx) * u + (mean[1] + cy) * v
        r = centroid[sel] - point
        r -= np.outer(r @ a, a)
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        if area[sel] @ (n[sel] * r).sum(1) > -0.85 * area[sel].sum():
            continue
        t = P @ a
        out.append([point, a, radius, float(t.min()), float(t.max())])
    return out


def _coaxial(p, q):
    """Span of q along the axis of p if both share that axis and touch, else None."""
    if abs(p[1] @ q[1]) < 0.999:
        return None
    d = q[0] - p[0]
    if np.linalg.norm(d - (d @ p[1]) * p[1]) > 0.2 * min(p[2], q[2]):
        return None
    lo, hi = sorted((d @ p[1] + q[3] * (q[1] @ p[1]), d @ p[1] + q[4] * (q[1] @ p[1])))
    gap = max(0.3, 0.2 * min(p[2], q[2]))
    return (lo, hi) if lo <= p[4] + gap and hi >= p[3] - gap else None


def _ray(corner, edge1, edge2, origin, direction):
    """Distance to the first triangle hit, inf if none."""
    p = np.cross(direction, edge2)
    det = (edge1 * p).sum(1)
    ok = np.abs(det) > 1e-12
    inv = 1 / np.where(ok, det, 1)
    s = origin - corner
    u = (s * p).sum(1) * inv
    q = np.cross(s, edge1)
    v = (q @ direction) * inv
    t = (edge2 * q).sum(1) * inv
    hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-9)
    return t[hit].min(initial=np.inf)


def find_holes(triangles) -> list[Hole]:
    """triangles (n,3,3) of a closed part with consistent outward orientation -> holes."""
    V, tri, n, area = _mesh(triangles)
    if not len(tri):
        return []
    centroid = V[tri].mean(1)
    edge = np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    key = edge[:, 0] * len(V) + edge[:, 1]
    order = np.argsort(key, kind="stable")
    pair = np.flatnonzero(key[order[1:]] == key[order[:-1]])
    t1, t2 = order[pair] // 3, order[pair + 1] // 3
    cosine = (n[t1] * n[t2]).sum(1)
    smooth = cosine > np.cos(np.radians(40))
    crease = smooth & (cosine < np.cos(np.radians(2)))
    ev = edge[order[pair[crease]]]
    d = V[ev[:, 1]] - V[ev[:, 0]]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t1, t2 = t1[smooth], t2[smooth]

    # Holes are usually square to a flat face; wall generators cover the other cases.
    axes = []
    for a in (*_directions(n, area, 0.01 * area.sum(), 8), *np.eye(3), *_directions(d, np.ones(len(d)), 8, 12)):
        if all(abs(a @ b) < 0.9986 for b in axes):
            axes.append(a)
    found = [bore for a in axes[:24] for bore in _bores(V, tri, n, area, centroid, t1, t2, a)]

    # Join duplicates and the bands of one bore.
    found.sort(key=lambda b: b[3] - b[4])
    bores = []
    for b in found:
        for p in bores:
            span = _coaxial(p, b)
            if span and max(p[2], b[2]) < 1.2 * min(p[2], b[2]):
                p[3], p[4] = min(p[3], span[0]), max(p[4], span[1])
                break
        else:
            bores.append(b)

    # A touching coaxial cylinder at least 20% wider is the counterbore of the narrower one.
    seats, used = {}, set()
    for i, p in sorted(enumerate(bores), key=lambda x: x[1][2]):
        if i in used:
            continue
        for j, q in enumerate(bores):
            span = _coaxial(p, q)
            if j == i or j in used or not span or q[2] < 1.2 * p[2]:
                continue
            used.add(j)
            if i not in seats or span[1] - span[0] > seats[i][1]:
                seats[i] = (q[2], span[1] - span[0], 1 if sum(span) > p[3] + p[4] else -1)

    corner, edge1, edge2 = V[tri[:, 0]], V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]
    low, high = V[tri].min(1), V[tri].max(1)
    holes = []
    for i, (point, a, radius, start, end) in enumerate(bores):
        if i in used:
            continue
        length = end - start
        center = point + a * (start + end) / 2
        origin = center + 0.137 * radius * _perpendicular(a)[0]  # off the axis: avoids the floor's hub vertex
        reach = length / 2 + radius  # a floor, or a drill point, is at most this far
        near = np.flatnonzero(((low <= origin + reach) & (high >= origin - reach)).all(1))
        closed = [_ray(corner[near], edge1[near], edge2[near], origin, s * a) < reach for s in (1, -1)]
        seat_radius, seat_depth, sign = seats.get(i, (0.0, 0.0, 0))
        if not sign:
            sign = -1 if closed[0] else 1
        holes.append(Hole(tuple(map(float, center)), tuple(map(float, a * sign)), float(radius), float(length),
                          float(seat_radius), not any(closed), float(seat_depth)))
    return holes
