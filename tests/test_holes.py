"""Hole detection on synthetic tessellated plates."""
import time
import unittest

import numpy as np

from fdmfem.holes import find_holes

W, H = 30.0, 8.0  # plate half-width and thickness, mm


def circle(radius, z, n, center=(0, 0), phase=0.0):
    t = 2 * np.pi * (np.arange(n) + phase) / n
    return np.column_stack((center[0] + radius * np.cos(t), center[1] + radius * np.sin(t), np.full(n, z)))


def square(half, z, n):
    ring = circle(1, z, n)
    ring[:, :2] *= half / np.abs(ring[:, :2]).max(1, keepdims=True)
    return ring


def rounded(half, corner, z, n):
    """Square outline with rounded corners (rays from the center)."""
    d = circle(1, 0, n)[:, :2]
    lo, hi = np.zeros(n), np.full(n, 2 * half)
    for _ in range(50):
        mid = (lo + hi) / 2
        q = np.abs(d * mid[:, None]) - (half - corner)
        inside = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) < corner
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return np.column_stack((d * lo[:, None], np.full(n, z)))


def point(z, n):
    return np.tile([0.0, 0.0, z], (n, 1))


def loft(rings):
    """Closed surface through consecutive rings, oriented outward."""
    tris = []
    for a, b in zip(rings, rings[1:]):
        a2, b2 = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
        tris += [np.stack((a, a2, b2), 1), np.stack((a, b2, b), 1)]
    t = np.concatenate(tris)
    volume = np.einsum("ij,ij->", t[:, 0], np.cross(t[:, 1], t[:, 2]))
    return t if volume > 0 else t[:, [0, 2, 1]]


def zipper(a, b):
    """Band between rings with different segment counts, as CAD tessellators make them."""
    i = j = 0
    tris = []
    while i < len(a) or j < len(b):
        if j >= len(b) or (i < len(a) and (i + 1) / len(a) <= (j + 1) / len(b)):
            tris.append((a[i % len(a)], a[(i + 1) % len(a)], b[j % len(b)]))
            i += 1
        else:
            tris.append((a[i % len(a)], b[(j + 1) % len(b)], b[j % len(b)]))
            j += 1
    return np.array(tris)


def dimple(r, n=64, rings=9):
    return loft([point(0, n), square(W / 2, 0, n), square(W / 2, H, n),
                 *[circle(r * np.cos(p), H - r * np.sin(p), n) for p in np.linspace(0, np.pi / 2, rings)[:-1]],
                 point(H - r, n)])


def through(r=4.0, n=48, phase=0.0, center=(0, 0)):
    outer = [square(W / 2, 0, n), square(W / 2, H, n)]
    return loft([*outer, circle(r, H, n, center), circle(r, 0, n, center, phase), outer[0]])


def counterbored(r=2.2, seat=4.0, depth=3.0, n=40):
    outer = [square(W / 2, 0, n), square(W / 2, H, n)]
    return loft([*outer, circle(seat, H, n), circle(seat, H - depth, n), circle(r, H - depth, n),
                 circle(r, 0, n), outer[0]])


def blind(r=3.0, depth=5.0, tip=0.0, n=32):
    return loft([point(0, n), square(W / 2, 0, n), square(W / 2, H, n), circle(r, H, n),
                 circle(r, H - depth, n), point(H - depth - tip, n)])


def inclined(r=3.0, angle=30.0, n=48):
    a = np.array([np.sin(np.radians(angle)), 0, np.cos(np.radians(angle))])
    u, w = np.array([a[2], 0, -a[0]]), np.array([0.0, 1, 0])

    def ring(z):
        t = 2 * np.pi * np.arange(n) / n
        p = r * (np.outer(np.cos(t), u) + np.outer(np.sin(t), w))
        return p + np.outer((z - H / 2 - p[:, 2]) / a[2], a) + [0, 0, H / 2]

    outer = [square(W / 2, 0, n), square(W / 2, H, n)]
    return loft([*outer, ring(H), ring(0), outer[0]]), a


def rim_fillet(r=4.0, fillet=1.5, n=48, steps=8):
    outer = [square(W / 2, 0, n), square(W / 2, H, n)]
    rim = [circle(r + fillet * (1 - np.sin(p)), H - fillet + fillet * np.cos(p), n)
           for p in np.linspace(0, np.pi / 2, steps)]
    return loft([*outer, *rim, circle(r, 0, n), outer[0]])


class HoleTests(unittest.TestCase):
    def one(self, triangles, radius, length, is_through=True):
        holes = find_holes(triangles)
        self.assertEqual(len(holes), 1, holes)
        h = holes[0]
        self.assertAlmostEqual(h.radius, radius, delta=0.02)
        self.assertAlmostEqual(h.length, length, delta=0.05)
        self.assertIs(h.through, is_through)
        return h

    def test_straight(self):
        for n, phase in ((48, 0), (12, 0), (16, 0.5)):  # fine, coarse, zigzag triangles
            h = self.one(through(4, n, phase), 4, H)
            np.testing.assert_allclose(h.center, (0, 0, H / 2), atol=0.02)
            self.assertGreater(abs(h.axis[2]), 0.999)
            self.assertEqual(h.seat_radius, 0)

    def test_uneven_tessellation(self):
        def flip(t):
            return t[:, [0, 2, 1]]

        bands = [zipper(square(W / 2, 0, 24), square(W / 2, H, 40)),
                 zipper(square(W / 2, H, 40), circle(4, H, 40)),
                 zipper(circle(4, H, 40), circle(4, 0, 24)),
                 zipper(circle(4, 0, 24), square(W / 2, 0, 24))]
        part = np.concatenate(bands)
        if np.einsum("ij,ij->", part[:, 0], np.cross(part[:, 1], part[:, 2])) < 0:
            part = flip(part)
        self.one(part, 4, H)

    def test_inclined(self):
        triangles, a = inclined()
        h = find_holes(triangles)[0]
        self.assertAlmostEqual(h.radius, 3, delta=0.02)
        self.assertGreater(abs(np.dot(h.axis, a)), 0.9999)
        np.testing.assert_allclose(h.center, (0, 0, H / 2), atol=0.05)
        self.assertTrue(h.through)

    def test_rotated_part(self):
        q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
        q *= np.sign(np.linalg.det(q))
        h = self.one(counterbored() @ q.T, 2.2, H - 3)
        self.assertAlmostEqual(h.seat_radius, 4, delta=0.02)
        self.assertGreater(np.dot(h.axis, q[:, 2]), 0.9999)

    def test_counterbore(self):
        h = self.one(counterbored(), 2.2, H - 3)
        self.assertAlmostEqual(h.seat_radius, 4, delta=0.02)
        self.assertAlmostEqual(h.seat_depth, 3, delta=0.02)
        self.assertGreater(h.axis[2], 0.999)  # towards the counterbore
        flipped = find_holes(counterbored()[:, [0, 2, 1]] * [1, 1, -1])[0]  # counterbore underneath
        self.assertLess(flipped.axis[2], -0.999)
        self.assertAlmostEqual(flipped.seat_radius, 4, delta=0.02)

    def test_blind(self):
        for tip in (0.0, 1.8):
            h = self.one(blind(tip=tip), 3, 5, False)
            self.assertGreater(h.axis[2], 0.999)  # towards the opening

    def test_rim_fillet(self):
        h = find_holes(rim_fillet())
        self.assertEqual(len(h), 1, h)
        self.assertAlmostEqual(h[0].radius, 4, delta=0.03)
        self.assertEqual(h[0].seat_radius, 0)

    def test_two_holes_and_tube(self):
        two = np.concatenate((through(2), through(5) + [W + 5, 0, 0]))
        self.assertEqual(sorted(round(h.radius, 2) for h in find_holes(two)), [2, 5])
        n = 36
        tube = loft([circle(9, 0, n), circle(9, H, n), circle(5, H, n), circle(5, 0, n), circle(9, 0, n)])
        self.one(tube, 5, H)

    def test_negatives(self):
        n = 64
        boss = loft([point(0, n), square(W / 2, 0, n), square(W / 2, H, n), circle(5, H, n),
                     circle(5, H + 6, n), point(H + 6, n)])
        corners = loft([point(0, n), rounded(10, 4, 0, n), rounded(10, 4, H, n), point(H, n)])
        puck = loft([point(0, n), circle(8, 0, n),
                     *[circle(6 + 2 * np.cos(p), H - 2 + 2 * np.sin(p), n) for p in np.linspace(0, np.pi / 2, 9)],
                     point(H, n)])
        pocket = loft([point(0, n), square(W / 2, 0, n), square(W / 2, H, n), rounded(8, 3, H, n),
                       rounded(8, 3, 2, n), point(2, n)])
        square_hole = loft([square(W / 2, 0, n), square(W / 2, H, n), square(4, H, n), square(4, 0, n),
                            square(W / 2, 0, n)])
        hexagon = through(4, 6)
        for name, part in dict(boss=boss, corners=corners, puck=puck, pocket=pocket, square=square_hole,
                               hexagon=hexagon, dimple=dimple(5), fine_dimple=dimple(5, 128, 46)).items():
            self.assertEqual(find_holes(part), [], name)

    def test_speed(self):
        part = np.concatenate([through(3, 1256) + [(i % 5) * 40, (i // 5) * 40, 0] for i in range(20)])
        self.assertGreater(len(part), 200_000)
        start = time.perf_counter()
        holes = find_holes(part)
        elapsed = time.perf_counter() - start
        print(f"\n{len(part)} triangles, {len(holes)} holes in {elapsed:.2f} s")
        self.assertEqual(len(holes), 20)
        self.assertLess(elapsed, 2.0)


if __name__ == "__main__":
    unittest.main()
