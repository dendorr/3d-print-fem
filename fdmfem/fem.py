"""Eight-node brick elements with full Gaussian integration and nodal 3x3 blocks (mm, N, MPa, build frame).

Constraints hold displacement components in per-node local axes, so a support can act in any direction.
Held rows and columns of the rotated matrix are decoupled, not removed: the size never changes, so one
multigrid hierarchy serves every contact state. One-sided components only push along their +axis
(frictionless contact), solved with an active set.
"""
from dataclasses import dataclass

import numpy as np
import pyamg
import scipy.sparse as sp
from scipy import ndimage
from scipy.optimize import nnls
from scipy.sparse.linalg import cg


NODE_OFFS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                      [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
_NAT = 2 * NODE_OFFS - 1
FACE_LOCAL = {(ax, sd): [a for a in range(8) if NODE_OFFS[a][ax] == sd] for ax in range(3) for sd in (0, 1)}


def bond(P: np.ndarray) -> np.ndarray:
    """Rotate stresses in Voigt order 11, 22, 33, 23, 13, 12."""
    a = P
    M = np.empty(P.shape[:-2] + (6, 6))
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    for I, (i, j) in enumerate(pairs):
        for J, (k, l) in enumerate(pairs):
            if J < 3:
                M[..., I, J] = a[..., i, k] * a[..., j, l]
            else:
                M[..., I, J] = a[..., i, k] * a[..., j, l] + a[..., i, l] * a[..., j, k]
    return M


def frames_from_tangent(t: np.ndarray) -> np.ndarray:
    """Local material axes with the first axis tangent to the wall."""
    t = t / np.linalg.norm(t, axis=1, keepdims=True)
    z = np.zeros_like(t)
    z[:, 2] = 1.0
    e2 = np.cross(z, t)
    return np.stack([t, e2, z], axis=-1)


def _B_at(xi, eta, zeta, h):
    dN = np.zeros((8, 3))
    for a in range(8):
        xa, ya, za = _NAT[a]
        dN[a, 0] = xa * (1 + eta * ya) * (1 + zeta * za) / 8
        dN[a, 1] = ya * (1 + xi * xa) * (1 + zeta * za) / 8
        dN[a, 2] = za * (1 + xi * xa) * (1 + eta * ya) / 8
    dN *= 2.0 / h
    B = np.zeros((6, 24))
    for a in range(8):
        nx, ny, nz = dN[a]
        c = 3 * a
        B[0, c] = nx
        B[1, c + 1] = ny
        B[2, c + 2] = nz
        B[3, c + 1] = nz
        B[3, c + 2] = ny
        B[4, c] = nz
        B[4, c + 2] = nx
        B[5, c] = ny
        B[5, c + 1] = nx
    return B


def element_basis(h):
    spacing = np.broadcast_to(np.asarray(h, float), (3,))
    g = 1 / np.sqrt(3)
    G = np.zeros((6, 6, 24, 24))
    w = np.prod(spacing / 2)
    for xi in (-g, g):
        for eta in (-g, g):
            for ze in (-g, g):
                B = _B_at(xi, eta, ze, spacing)
                G += w * np.einsum("ia,jb->ijab", B, B)
    B0 = _B_at(0.0, 0.0, 0.0, spacing)
    return G.reshape(36, 576), B0


@dataclass
class NodeConstraints:
    nodes: np.ndarray  # (k,) constrained nodes, unique and sorted
    Q: np.ndarray      # (k,3,3) orthonormal local axes in columns
    comp: np.ndarray   # (k,3) held local components
    uni: np.ndarray    # (k,3) one-sided: the support only pushes along +axis
    val: np.ndarray    # (k,3) imposed local displacement, mm


def build_constraints(fixed=(), directional=()) -> NodeConstraints:
    """Constraints from node lists.

    fixed:       [(nodes, values (m,3) or None)]: all three global components held or imposed.
    directional: [(nodes, directions (m,3) or (3,), one_sided)]: no displacement along the direction
                 (the support pushes the part towards +direction).
    Several directions on one node become orthonormal local axes; fixed nodes win over directions.
    """
    fxn = [np.asarray(n, np.int64).ravel() for n, _ in fixed]
    fxv = [np.zeros((len(n), 3)) if v is None else np.asarray(v, float).reshape(-1, 3)
           for (_, v), n in zip(fixed, fxn)]
    fxn = np.concatenate([np.zeros(0, np.int64), *fxn])
    fxv = np.concatenate([np.zeros((0, 3)), *fxv])
    fxn, first = np.unique(fxn, return_index=True)
    fxv = fxv[first]
    dn, dd, du = [np.zeros(0, np.int64)], [np.zeros((0, 3))], [np.zeros(0, bool)]
    for nodes, dirs, uni in directional:
        nodes = np.asarray(nodes, np.int64).ravel()
        d = np.broadcast_to(np.asarray(dirs, float), (len(nodes), 3))
        dn.append(nodes)
        dd.append(d / np.linalg.norm(d, axis=1, keepdims=True))
        du.append(np.broadcast_to(np.asarray(uni, bool), (len(nodes),)))
    dn, dd, du = np.concatenate(dn), np.concatenate(dd), np.concatenate(du)
    keep = ~np.isin(dn, fxn)
    dn, dd, du = dn[keep], dd[keep], du[keep]
    un = np.unique(dn)
    k = len(un)
    Q = np.zeros((k, 3, 3))
    comp = np.zeros((k, 3), bool)
    uni = np.zeros((k, 3), bool)
    m = np.zeros(k, np.int64)  # axes already set per node
    if k:
        order = np.argsort(dn, kind="stable")
        dn, dd, du = dn[order], dd[order], du[order]
        _, start, count = np.unique(dn, return_index=True, return_counts=True)
        rank = np.arange(len(dn)) - np.repeat(start, count)
        pos = np.searchsorted(un, dn)
        for r in range(int(count.max())):  # Gram-Schmidt, one direction per node at a time
            sel = rank == r
            i, d, one = pos[sel], dd[sel].copy(), du[sel]
            for c in range(3):
                d -= (np.einsum("ij,ij->i", d, Q[i, :, c]) * (c < m[i]))[:, None] * Q[i, :, c]
            norm = np.linalg.norm(d, axis=1)
            ok = (norm > 0.3) & (m[i] < 3)  # nearly parallel directions add nothing
            i, d, norm, one = i[ok], d[ok], norm[ok], one[ok]
            Q[i, :, m[i]] = d / norm[:, None]
            comp[i, m[i]] = True
            uni[i, m[i]] = one
            m[i] += 1
        single, double = m == 1, m == 2
        e1 = Q[single, :, 0]
        e2 = np.cross(e1, np.eye(3)[np.argmin(np.abs(e1), axis=1)])
        e2 /= np.linalg.norm(e2, axis=1, keepdims=True)
        Q[single, :, 1], Q[single, :, 2] = e2, np.cross(e1, e2)
        Q[double, :, 2] = np.cross(Q[double, :, 0], Q[double, :, 1])
    nodes = np.concatenate([fxn, un])
    Q = np.concatenate([np.broadcast_to(np.eye(3), (len(fxn), 3, 3)), Q])
    comp = np.concatenate([np.ones((len(fxn), 3), bool), comp])
    uni = np.concatenate([np.zeros((len(fxn), 3), bool), uni])
    val = np.concatenate([fxv, np.zeros((k, 3))])
    o = np.argsort(nodes)
    return NodeConstraints(nodes[o], Q[o], comp[o], uni[o], val[o])


class VoxelFEM:
    def __init__(self, idx: np.ndarray, spacing: float | np.ndarray, origin: np.ndarray):
        self.idx = idx
        self.spacing = np.broadcast_to(np.asarray(spacing, float), (3,))
        self.origin = np.asarray(origin, float)
        E = len(idx)
        n = idx.max(0) + 2
        nodes_full = ((idx[:, None, :] + NODE_OFFS[None]) * np.array([n[1] * n[2], n[2], 1])).sum(-1)
        uniq, inv = np.unique(nodes_full.ravel(), return_inverse=True)
        self.enodes = inv.reshape(E, 8).astype(np.int64)
        self.n_nodes = len(uniq)
        gi = np.stack(np.unravel_index(uniq, n), -1)
        self.node_xyz = self.origin + gi * self.spacing
        self.edof = (3 * self.enodes[:, :, None] + np.arange(3)).reshape(E, 24)
        self.ndof = 3 * self.n_nodes
        self.Gflat, self.B0 = element_basis(self.spacing)
        self._near = None
        # Corner strain operators. Each shear is taken mid-edge (varying only across its own plane), which
        # drops the parasitic shear a trilinear brick shows in bending.
        self.Bc = np.stack([_B_at(a, b, c, self.spacing) for a, b, c in _NAT])
        for k, (a, b, c) in enumerate(_NAT):
            for row, at in ((3, (a, 0, 0)), (4, (0, b, 0)), (5, (0, 0, c))):
                self.Bc[k, row] = _B_at(*at, self.spacing)[row]

    def _build_pattern(self):
        E = len(self.idx)
        nn = self.n_nodes
        a = np.repeat(self.enodes, 8, axis=1)
        b = np.tile(self.enodes, (1, 8))
        keys = (a * nn + b).ravel()
        del a, b
        uk, inv = np.unique(keys, return_inverse=True)
        del keys
        rows = (uk // nn).astype(np.int64)
        cols = (uk % nn).astype(np.int32)
        indptr = np.searchsorted(rows, np.arange(nn + 1)).astype(np.int64)
        indices = inv.reshape(E, 64).astype(np.int32 if len(uk) < 2**31 - 1 else np.int64)
        return indices, cols, indptr, len(uk)

    def assemble(self, Ce: np.ndarray) -> sp.bsr_matrix:
        """Assemble stiffness in blocks of three displacement components per node."""
        inv, cols, indptr, nnzb = self._build_pattern()
        E = len(Ce)
        data = np.zeros((nnzb, 3, 3))
        chunk = 3000
        for s in range(0, E, chunk):
            Ke = (Ce[s:s + chunk].reshape(-1, 36) @ self.Gflat).reshape(-1, 8, 3, 8, 3)
            Ke = Ke.transpose(0, 1, 3, 2, 4).reshape(-1, 64, 3, 3)
            ii = inv[s:s + chunk].ravel()
            for i in range(3):
                for j in range(3):
                    data[:, i, j] += np.bincount(ii, weights=Ke[:, :, i, j].ravel(), minlength=nnzb)
        return sp.bsr_matrix((data, cols, indptr), shape=(self.ndof, self.ndof))

    def element_grid(self) -> np.ndarray:
        """Cell grid holding the element number, -1 where empty."""
        grid = np.full(tuple(self.idx.max(0) + 1), -1)
        grid[tuple(self.idx.T)] = np.arange(len(self.idx))
        return grid

    def exposed_faces(self, mask=None) -> dict:
        """Exposed quadrilaterals: elem, axis, nodes (F,4), normal, center, and `void`, the center of the
        empty cell each face looks into. All coordinates in the build frame."""
        padded = np.pad(self.element_grid() >= 0 if mask is None else mask, 1)
        parts = []
        for (axis, side), corners in FACE_LOCAL.items():
            neighbor = self.idx + 1
            neighbor[:, axis] += 2 * side - 1
            elem = np.flatnonzero(~padded[tuple(neighbor.T)])
            normal = np.zeros((len(elem), 3))
            normal[:, axis] = 2 * side - 1
            parts.append((elem, np.full(len(elem), axis), self.enodes[elem][:, corners], normal))
        elem, axis, nodes, normal = map(np.concatenate, zip(*parts))
        cell = self.origin + (self.idx[elem] + 0.5) * self.spacing
        return dict(elem=elem, axis=axis, nodes=nodes, normal=normal,
                    center=cell + 0.5 * self.spacing * normal, void=cell + self.spacing * normal)

    def surface_faces(self, mask):
        """Return nodes and normal axes of exposed quadrilaterals."""
        f = self.exposed_faces(mask)
        return f["nodes"], f["axis"]

    def interpolate(self, u: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Trilinear displacement (n,3) at build-frame points; outside the part, from the nearest element."""
        if self._near is None:
            grid = self.element_grid()
            near = ndimage.distance_transform_edt(grid < 0, sampling=self.spacing,
                                                  return_distances=False, return_indices=True)
            self._near = grid[tuple(near)]
        cell = np.floor((points - self.origin) / self.spacing).astype(np.int64)
        elem = self._near[tuple(np.clip(cell, 0, np.array(self._near.shape) - 1).T)]
        xi = np.clip((points - self.origin) / self.spacing - self.idx[elem], 0.0, 1.0)
        U = u.reshape(-1, 3)
        out = np.zeros((len(points), 3))
        for a in range(8):
            out += np.prod(np.where(NODE_OFFS[a] == 1, xi, 1 - xi), axis=1)[:, None] * U[self.enodes[elem, a]]
        return out

    def rigid_modes(self) -> np.ndarray:
        xyz = self.node_xyz - self.node_xyz.mean(0)
        Bm = np.zeros((self.n_nodes, 3, 6))
        for d in range(3):
            Bm[:, d, d] = 1.0
        x, y, z = xyz.T
        Bm[:, 0, 3], Bm[:, 1, 3] = -y, x
        Bm[:, 1, 4], Bm[:, 2, 4] = -z, y
        Bm[:, 0, 5], Bm[:, 2, 5] = z, -x
        return Bm

    def system(self, K, cons: NodeConstraints) -> "System":
        return System(self, K, cons)

    def displacements(self, stiffness, fixed, loads):
        system = self.system(self.assemble(stiffness), build_constraints(fixed=[(fixed, None)]))
        return system.solve(loads, tol=1e-8)[0].reshape(-1, 3)

    def strains(self, u: np.ndarray) -> np.ndarray:
        ue = u[self.edof]
        return ue @ self.B0.T

    def corner_strains(self, u: np.ndarray) -> np.ndarray:
        """Strains (8,E,6) at the corners, in NODE_OFFS order."""
        ue = u[self.edof]
        return np.stack([ue @ B.T for B in self.Bc])


class System:
    """K u = F with local-axis constraints, one-sided contact and a reusable multigrid hierarchy."""

    def __init__(self, fem: VoxelFEM, K: sp.bsr_matrix, cons: NodeConstraints):
        n = fem.n_nodes
        self.fem, self.cons, self.cache = fem, cons, {}
        self.row = np.repeat(np.arange(n), np.diff(K.indptr))
        held = np.zeros(n, bool)
        held[cons.nodes] = True
        self.touched = np.flatnonzero(held[self.row] | held[K.indices])
        data = K.data
        if not np.allclose(cons.Q, np.eye(3)):
            Q = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
            Q[cons.nodes] = cons.Q
            data = data.copy()
            for s in range(0, len(self.touched), 100_000):  # bounds the temporaries
                b = self.touched[s:s + 100_000]
                data[b] = Q[self.row[b]].transpose(0, 2, 1) @ data[b] @ Q[K.indices[b]]
        self.Kq = sp.bsr_matrix((data, K.indices, K.indptr), shape=K.shape)
        self.diag = np.flatnonzero(self.row == K.indices)  # one block per node, in node order
        dq = np.einsum("kii->ki", data[self.diag[cons.nodes]])
        self.dq = np.where(dq > 0, dq, 1.0)
        # node positions scaled by the part size, for the rigid-body checks
        self.x = (fem.node_xyz - fem.node_xyz.mean(0)) / np.ptp(fem.node_xyz, axis=0).max()

    def to_local(self, v: np.ndarray) -> np.ndarray:
        q = np.array(v, float).reshape(-1, 3)
        nodes = self.cons.nodes
        q[nodes] = np.einsum("kji,kj->ki", self.cons.Q, q[nodes])
        return q.ravel()

    def to_global(self, q: np.ndarray) -> np.ndarray:
        u = np.array(q, float).reshape(-1, 3)
        nodes = self.cons.nodes
        u[nodes] = np.einsum("kij,kj->ki", self.cons.Q, u[nodes])
        return u.ravel()

    def matrix(self, act: np.ndarray, soft: np.ndarray | None = None) -> sp.bsr_matrix:
        """Rotated stiffness with the active components decoupled, and weak springs on the `soft` ones."""
        K, nodes, b = self.Kq, self.cons.nodes, self.touched
        free = np.ones((self.fem.n_nodes, 3))
        free[nodes] = ~act
        data = K.data.copy()
        data[b] *= free[self.row[b]][:, :, None] * free[K.indices[b]][:, None, :]
        k, c = np.nonzero(act)
        data[self.diag[nodes[k]], c, c] = self.dq[k, c]
        if soft is not None:
            k, c = np.nonzero(soft)
            data[self.diag[nodes[k]], c, c] += 1e-4 * self.dq[k, c]
        return sp.bsr_matrix((data, K.indices, K.indptr), shape=K.shape)

    def _wrench(self, mask: np.ndarray) -> np.ndarray:
        """Rows [axis, x cross axis] of the selected components: both what they block and what they react."""
        k, c = np.nonzero(mask)
        q = self.cons.Q[k, :, c]
        return np.hstack((q, np.cross(self.x[self.cons.nodes[k]], q)))

    def _free_motion(self, act: np.ndarray):
        """A rigid motion (6,) left free by the active components, or None."""
        C = self._wrench(act)
        value, vector = np.linalg.eigh(C.T @ C)
        return vector[:, 0] if value[0] <= 1e-9 * max(value[-1], 1.0) else None

    def _check_held(self, F: np.ndarray):
        cons = self.cons
        free = self._free_motion(cons.comp)
        if free is not None:
            slide = np.linalg.norm(free[3:]) < 1e-3
            axis = free[:3] if slide else free[3:]
            axis = np.round(axis / np.linalg.norm(axis), 2) + 0.0
            raise ValueError("The part is not held: it can still "
                             f"{'slide along' if slide else 'rotate about a line parallel to'} "
                             f"({', '.join(f'{v:g}' for v in axis)}) in build axes. "
                             "Add a screw or a support, or bond the support.")
        one = cons.comp & cons.uni
        load = np.r_[F.sum(0), np.cross(self.x, F).sum(0)]
        if not one.any() or not np.any(load):
            return
        # Static equilibrium: two-sided reactions take any sign, one-sided ones only push.
        _, s, vt = np.linalg.svd(self._wrench(cons.comp & ~cons.uni), full_matrices=False)
        two = vt[s > 1e-9 * s.max(initial=0)]
        _, residual = nnls(np.vstack((two, -two, self._wrench(one))).T, -load, maxiter=1000)
        if residual > 1e-6 * np.linalg.norm(load):
            raise ValueError("The supports cannot balance these loads: the part lifts off or moves as a rigid "
                             "body. Add a screw on the lifting side or bond the support.")

    def _linear(self, A, b, x0, cache, tol, act):
        if not np.any(b):
            return np.zeros_like(b)
        diag = A.diagonal()
        # A hierarchy built for another contact state converges several times slower than a rebuild costs.
        if "ml" in cache and (not np.array_equal(cache["act"], act) or cache["diag"].shape != diag.shape
                              or np.linalg.norm(diag - cache["diag"]) > 0.1 * np.linalg.norm(diag)):
            cache.clear()
        x, info = x0, 1
        if "ml" in cache:
            x, info = cg(A, b, x0=x0, rtol=tol, maxiter=120, M=cache["ml"])
        if info:
            cache.clear()  # release the old hierarchy before building the new one
            modes = self.fem.rigid_modes()
            modes[self.cons.nodes] = np.einsum("kji,kjm->kim", self.cons.Q, modes[self.cons.nodes])
            ml = pyamg.smoothed_aggregation_solver(
                A, B=modes.reshape(-1, 6), max_coarse=500, strength=("symmetric", {"theta": 0.0}),
                smooth="jacobi", improve_candidates=None, coarse_solver="splu",
                # one sweep each way keeps the preconditioner symmetric at half the cost of two symmetric ones.
                # Point, not block: pyamg 5.3 inverts some well-conditioned 3x3 blocks wrongly and CG diverges.
                presmoother=("gauss_seidel", {"sweep": "forward"}),
                postsmoother=("gauss_seidel", {"sweep": "backward"}))
            cache.update(ml=ml.aspreconditioner(), diag=diag, act=act.copy())
            x, info = cg(A, b, x0=x, rtol=tol, maxiter=1000, M=cache["ml"])
        if info or not np.isfinite(x).all():
            residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
            raise RuntimeError(f"Static FEM did not converge (relative residual {residual:.2g})")
        return x

    def solve(self, F, val=None, x0=None, act0=None, cache=None, tol=1e-7, max_contact_iter=100):
        """Solve for nodal forces F ((n_nodes,3) or flat, N). Returns (u flat in mm, active components,
        contact iterations).

        val:  (k,3) imposed local displacements (default cons.val)
        act0: initial active set of the one-sided components, e.g. from a similar load case
        Raises ValueError when the constraints cannot hold the part against F.
        """
        cons = self.cons
        cache = self.cache if cache is None else cache
        val = cons.val if val is None else val
        nodes, one = cons.nodes, cons.comp & cons.uni
        F = np.asarray(F, float).reshape(-1, 3)
        self._check_held(F)
        Fq = self.to_local(F)
        x = None if x0 is None else self.to_local(x0)

        def right_side(act):
            imposed = np.zeros((self.fem.n_nodes, 3))
            imposed[nodes] = np.where(act, val, 0.0)
            rhs = Fq - self.Kq @ imposed.ravel()
            k, c = np.nonzero(act)
            rhs.reshape(-1, 3)[nodes[k], c] = self.dq[k, c] * val[k, c]
            return rhs

        if act0 is not None:
            act = cons.comp & (~cons.uni | act0)
        elif one.any():
            # On very weak springs the part drifts towards the supports that will carry it: a far better
            # first guess than "everything touching", from which the contact front only creeps.
            act = cons.comp & ~cons.uni
            trial = self._linear(self.matrix(act, soft=one), right_side(act), x, {}, 1e-5, act)
            act = cons.comp & (~cons.uni | (trial.reshape(-1, 3)[nodes] < 0))
        else:
            act = cons.comp
        if self._free_motion(act) is not None:
            act = cons.comp.copy()
        current = max(tol, 1e-5) if one.any() else tol
        for it in range(1, max_contact_iter + 1):
            A, rhs = self.matrix(act), right_side(act)
            if x is not None:
                k, c = np.nonzero(act)
                x.reshape(-1, 3)[nodes[k], c] = val[k, c]
            x = self._linear(A, rhs, x, cache, current, act)
            if not one.any():
                return self.to_global(x), act, it
            r = (self.Kq @ x - Fq).reshape(-1, 3)[nodes]
            q = x.reshape(-1, 3)[nodes]
            release = one & act & (r < -1e-4 * max(np.abs(r[act]).max(initial=0), 1e-30))
            engage = one & ~act & (q < -1e-6 * max(np.abs(x).max(), 1e-30))
            if not release.any() and not engage.any():
                if current <= tol:
                    return self.to_global(x), act, it
                current = tol  # confirm the contact state on an accurate solution
                continue
            # An intermediate state must not float: if it would, release only the most pulled contacts.
            while self._free_motion((act | engage) & ~release) is not None and release.any():
                pulled = np.flatnonzero(release)
                pulled = pulled[np.argsort(r.ravel()[pulled])][:len(pulled) // 2]
                release = np.zeros_like(release)
                release.ravel()[pulled] = True
            if not release.any() and not engage.any():
                raise ValueError("The part is barely held: releasing the lifting contacts leaves it free to move. "
                                 "Add a screw on the lifting side or bond the support.")
            act = (act | engage) & ~release
        raise RuntimeError(f"Contact did not converge in {max_contact_iter} iterations")

    def reactions(self, u: np.ndarray, F: np.ndarray) -> np.ndarray:
        """Forces (n_nodes,3) in N that the supports apply to the nodes, build frame."""
        nodes = self.cons.nodes
        r = (self.Kq @ self.to_local(u) - self.to_local(F)).reshape(-1, 3)[nodes]
        out = np.zeros((self.fem.n_nodes, 3))
        out[nodes] = np.einsum("kij,kj->ki", self.cons.Q, np.where(self.cons.comp, r, 0.0))
        return out
