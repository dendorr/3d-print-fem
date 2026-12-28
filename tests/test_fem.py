"""Solver checks against analytical and equilibrium references."""
import unittest

import numpy as np

from fdmfem.fem import VoxelFEM, build_constraints

E, NU = 2000.0, 0.3
G = E / (2 * (1 + NU))


def isotropic():
    C = np.zeros((6, 6))
    C[:3, :3] = E * NU / ((1 + NU) * (1 - 2 * NU))
    C[:3, :3] += 2 * G * np.eye(3)
    C[3:, 3:] = G * np.eye(3)
    return C


def block(cells, spacing=1.0):
    idx = np.argwhere(np.ones(cells, bool))
    fem = VoxelFEM(idx, spacing, (0, 0, 0))
    return fem, fem.assemble(np.broadcast_to(isotropic(), (len(idx), 6, 6)))


def where(fem, mask_of_xyz):
    return np.flatnonzero(mask_of_xyz(*fem.node_xyz.T))


def on(fem, nodes, total):
    F = np.zeros((fem.n_nodes, 3))
    F[nodes] = np.asarray(total, float) / len(nodes)
    return F


def deflection(length, width, height, spacing, force=100.0):
    fem, K = block(tuple(int(round(v / s)) for v, s in zip((length, width, height), spacing)), spacing)
    root = where(fem, lambda x, y, z: x < 1e-9)
    tip = where(fem, lambda x, y, z: x > length - 1e-9)
    u = fem.system(K, build_constraints([(root, None)])).solve(on(fem, tip, (0, 0, -force)))[0]
    return -u.reshape(-1, 3)[tip, 2].mean()


def beam(length, width, height, force=100.0):
    return (force * length**3 / (3 * E * width * height**3 / 12)
            + force * length / (G * width * height * 5 / 6))


class CantileverTests(unittest.TestCase):
    def test_beam_theory(self):
        fem_mm, theory = deflection(100, 10, 10, (1, 1, 1)), beam(100, 10, 10)
        print(f"\ncantilever tip: FEM {fem_mm:.3f} mm, beam theory {theory:.3f} mm "
              f"({fem_mm / theory - 1:+.2%})")
        self.assertLess(abs(fem_mm / theory - 1), 0.03)

    def test_cubic_and_anisotropic_cells_agree(self):
        cubic = deflection(60, 6, 6, (1, 1, 1))
        for spacing in ((1, 1, 0.5), (1.5, 1, 0.75)):
            other = deflection(60, 6, 6, spacing)
            print(f"\ncells {spacing}: {other:.4f} mm vs cubic {cubic:.4f} mm ({other / cubic - 1:+.2%})")
            self.assertLess(abs(other / cubic - 1), 0.02)

    def test_patch_on_anisotropic_cells(self):
        fem, K = block((5, 4, 6), (1.0, 0.7, 0.4))
        x = fem.node_xyz
        field = x @ np.array([[1, 2, 0], [0, -1, 3], [1, 0, 2]]).T * 1e-3
        boundary = np.flatnonzero(((x < 1e-9) | (x > x.max(0) - 1e-9)).any(1))
        u = fem.system(K, build_constraints([(boundary, field[boundary])])).solve(
            np.zeros(fem.ndof), tol=1e-10)[0]
        np.testing.assert_allclose(u.reshape(-1, 3), field, atol=1e-8)
        points = np.random.default_rng(1).uniform(0, x.max(0), (50, 3))
        np.testing.assert_allclose(fem.interpolate(field.ravel(), points),
                                   points @ np.array([[1, 2, 0], [0, -1, 3], [1, 0, 2]]).T * 1e-3, atol=1e-12)


class ConstraintTests(unittest.TestCase):
    def test_oblique(self):
        fem, K = block((30, 4, 4))
        root, tip = where(fem, lambda x, y, z: x < 1e-9), where(fem, lambda x, y, z: x > 30 - 1e-9)
        d = np.array([0.0, 1, 1]) / np.sqrt(2)
        cons = build_constraints([(root, None)], [(tip, d, False)])
        U = fem.system(K, cons).solve(on(fem, tip, (0, 0, -10)))[0].reshape(-1, 3)
        self.assertLess(np.abs(U[tip] @ d).max(), 1e-6 * np.abs(U).max())
        self.assertGreater(np.abs(U[tip] @ [0, 1, -1]).mean() / np.sqrt(2), 1e-3)

    def plate(self):
        """A plate resting on a table, held down by a pin in the middle."""
        fem, K = block((40, 16, 4))
        pin = where(fem, lambda x, y, z: (z < 1e-9) & (abs(x - 20) <= 2) & (abs(y - 8) <= 2))
        floor = np.setdiff1d(where(fem, lambda x, y, z: z < 1e-9), pin)
        cons = build_constraints([(pin, None)], [(floor, (0, 0, 1), True)])
        right = where(fem, lambda x, y, z: (x > 40 - 1e-9) & (z > 4 - 1e-9))
        left = where(fem, lambda x, y, z: (x < 1e-9) & (z > 4 - 1e-9))
        return fem, fem.system(K, cons), cons, floor, left, right

    def test_prying(self):
        fem, system, cons, floor, _, right = self.plate()
        F = on(fem, right, (0, 3, 40))
        u, act, iterations = system.solve(F)
        U = u.reshape(-1, 3)
        R = system.reactions(u, F)
        lifted = floor[U[floor, 2] > 1e-6]
        touching = floor[np.abs(U[floor, 2]) <= 1e-9]
        scale = np.abs(R[floor, 2]).max()
        force = np.linalg.norm(R.sum(0) + F.sum(0)) / np.linalg.norm(F.sum(0))
        moment = np.linalg.norm(np.cross(fem.node_xyz, R + F).sum(0)) / np.linalg.norm(
            np.cross(fem.node_xyz, F).sum(0))
        print(f"\nprying: {iterations} iterations, {len(lifted)} lifted, {len(touching)} touching, "
              f"min table reaction {R[floor, 2].min():.2e} N, equilibrium force {force:.1e} moment {moment:.1e}")
        self.assertGreater(len(lifted), 50)
        self.assertGreater(len(touching), 20)
        self.assertGreater(fem.node_xyz[lifted, 0].mean(), 20)  # the loaded side lifts
        self.assertGreater(R[floor, 2].min(), -1e-4 * scale)    # the table only pushes
        self.assertGreater(U[floor, 2].min(), -1e-6 * np.abs(u).max())
        self.assertLess(force, 1e-4)
        self.assertLess(moment, 1e-4)
        # contact keeps the response proportional to the load
        u2 = system.solve(2 * F, act0=act)[0]
        np.testing.assert_allclose(u2, 2 * u, atol=1e-5 * np.abs(u).max())

    def test_mirrored_loads(self):
        fem, system, _, _, left, right = self.plate()
        a = system.solve(on(fem, right, (5, 0, 40)))[0].reshape(-1, 3)
        b = system.solve(on(fem, left, (-5, 0, 40)))[0].reshape(-1, 3)
        node = {tuple(p): i for i, p in enumerate(fem.node_xyz)}
        mirror = [node[(40 - x, y, z)] for x, y, z in fem.node_xyz]
        np.testing.assert_allclose(b[mirror] * [-1, 1, 1], a, atol=1e-5 * np.abs(a).max())

    def test_rigid_body_motion_is_reported(self):
        fem, K = block((10, 6, 4))
        floor = where(fem, lambda x, y, z: z < 1e-9)
        top = where(fem, lambda x, y, z: z > 4 - 1e-9)
        stops = where(fem, lambda x, y, z: (z < 1e-9) & (y < 1e-9) & ((x < 1e-9) | (x > 10 - 1e-9)))
        hinge = where(fem, lambda x, y, z: (z < 1e-9) & (x < 1e-9))
        push = on(fem, top, (0, 0, -10))
        for message, cons in (("not held", build_constraints()),
                              ("not held", build_constraints(directional=[(floor, (0, 0, 1), True)])),
                              ("rotate about", build_constraints([(hinge, None)]))):
            with self.assertRaisesRegex(ValueError, message):
                fem.system(K, cons).solve(push)
        cons = build_constraints(directional=[(floor, (0, 0, 1), True), (stops, (1, 0, 0), False),
                                              (stops, (0, 1, 0), False)])
        u = fem.system(K, cons).solve(push)[0]
        self.assertLess(np.abs(u).max(), 1.0)
        with self.assertRaisesRegex(ValueError, "cannot balance"):
            fem.system(K, cons).solve(-push)


if __name__ == "__main__":
    unittest.main()
