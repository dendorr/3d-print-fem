"""Eight-node brick elements with full Gaussian integration and nodal 3x3 blocks."""

import numpy as np
import pyamg
import scipy.sparse as sp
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


class VoxelFEM:
    def __init__(self, idx: np.ndarray, h: float | np.ndarray, origin: np.ndarray):
        self.idx = idx
        E = len(idx)
        n = idx.max(0) + 2
        nodes_full = ((idx[:, None, :] + NODE_OFFS[None]) * np.array([n[1] * n[2], n[2], 1])).sum(-1)
        uniq, inv = np.unique(nodes_full.ravel(), return_inverse=True)
        self.enodes = inv.reshape(E, 8).astype(np.int64)
        self.n_nodes = len(uniq)
        gi = np.stack(np.unravel_index(uniq, n), -1)
        self.node_xyz = np.asarray(origin, float) + gi * h
        self.edof = (3 * self.enodes[:, :, None] + np.arange(3)).reshape(E, 24)
        self.ndof = 3 * self.n_nodes
        self.Gflat, self.B0 = element_basis(h)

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

    def surface_faces(self, mask):
        """Return nodes and normal axes of exposed quadrilaterals."""
        padded = np.pad(mask, 1)
        faces, axes = [], []
        for (axis, side), corners in FACE_LOCAL.items():
            neighbor = self.idx + 1
            neighbor[:, axis] += 2 * side - 1
            outside = ~padded[tuple(neighbor.T)]
            faces.append(self.enodes[outside][:, corners])
            axes.append(np.full(len(faces[-1]), axis))
        return np.concatenate(faces), np.concatenate(axes)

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

    def displacements(self, stiffness, fixed, loads):
        free = np.ones(self.n_nodes, dtype=bool)
        free[fixed] = False
        dofs = np.repeat(free, 3)
        matrix = self.assemble(stiffness).tocsr()[dofs][:, dofs]
        rhs = loads[free].ravel()
        modes = self.rigid_modes()[free].reshape(-1, 6)
        hierarchy = pyamg.smoothed_aggregation_solver(
            matrix, B=modes, max_coarse=500, improve_candidates=None, coarse_solver="splu"
        )
        u, info = cg(matrix, rhs, rtol=1e-7, maxiter=1000, M=hierarchy.aspreconditioner())
        residual = np.linalg.norm(rhs - matrix @ u) / np.linalg.norm(rhs)
        if info or not np.isfinite(residual) or residual > 1e-6:
            raise RuntimeError(f"Static FEM did not converge (relative residual {residual:.2g})")
        result = np.zeros_like(loads)
        result[free] = u.reshape(-1, 3)
        return result

    def strains(self, u: np.ndarray) -> np.ndarray:
        ue = u[self.edof]
        return ue @ self.B0.T
