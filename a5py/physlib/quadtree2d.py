"""Adaptive 2D C2-continuous hierarchical cubic B-spline quadtree builder.

Builds the compact-spline arrays ``(root, tab1, c0, cn)`` consumed by
:class:`~a5py.data.bfield.quadtree2d.BfieldQuadtree2D` using a 3-level
(level 0, level 1 at h0/8, level 2 at h0/64) hierarchical cubic B-spline
(HB-spline) representation.

Every basis function at level L >= 1 is active only when its entire 4x4-cell
support lies strictly inside the refined region Omega_L (and inside the box).
Consequently, the summed spline S is globally C2 across all cell boundaries,
including hanging nodes and concave corners, and reduces to a single bicubic
polynomial on every leaf cell. Evaluating (S, S_RR, S_zz, S_RRzz) at cell
corners directly reproduces S in the compact-spline cell kernel.
"""
from typing import Callable, Literal, NamedTuple, Optional

import numpy as np
from scipy import linalg, sparse
from scipy.interpolate import RectBivariateSpline
from scipy.sparse import linalg as spla

LOG2DIM = 3
DIM = 1 << LOG2DIM        # 8 cells per patch edge
NPT = DIM + 1             # 9 corner points per patch edge
NCHILD = DIM * DIM        # 64 cells per patch
MAX_ZOOM = 2
SFINE = LOG2DIM * MAX_ZOOM  # 6 bits per coarse cell (h0 / 64)

EndCondition = Literal["not-a-knot", "natural"]
TargetFunc = Callable[..., np.ndarray]


class Quadtree2DData(NamedTuple):
    """Arrays produced by :func:`build_quadtree2d`."""

    root: np.ndarray
    tab1: np.ndarray
    c0: np.ndarray
    cn: np.ndarray


def _morton2d(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """Compute 2D Morton (Z-order) keys for non-negative integer coordinates."""
    x = np.asarray(ix, dtype=np.uint64)
    y = np.asarray(iy, dtype=np.uint64)

    def _split_bits(v: np.ndarray) -> np.ndarray:
        v = (v | (v << np.uint64(16))) & np.uint64(0x0000FFFF0000FFFF)
        v = (v | (v << np.uint64(8))) & np.uint64(0x00FF00FF00FF00FF)
        v = (v | (v << np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        v = (v | (v << np.uint64(2))) & np.uint64(0x3333333333333333)
        v = (v | (v << np.uint64(1))) & np.uint64(0x5555555555555555)
        return v

    return _split_bits(x) | (_split_bits(y) << np.uint64(1))


def _cubic_bspline_basis(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the 4 uniform cubic B-spline basis functions and their second
    derivatives on ``t in [0, 1]``.

    For a point ``u = i + t`` in cell ``[i, i+1]``, the 4 returned values
    correspond to centered B-splines at knots ``(i-1, i, i+1, i+2)``.

    Parameters
    ----------
    t : np.ndarray
        Local coordinates in ``[0, 1]`` of arbitrary shape ``(...)``.

    Returns
    -------
    b : np.ndarray
        Basis values of shape ``(..., 4)``.
    b2 : np.ndarray
        Unscaled second derivatives ``d^2 B / dt^2`` of shape ``(..., 4)``.
    """
    t = np.asarray(t, dtype=np.float64)
    om = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    b = np.stack([
        (om * om * om) / 6.0,
        (4.0 - 6.0 * t2 + 3.0 * t3) / 6.0,
        (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) / 6.0,
        t3 / 6.0,
    ], axis=-1)
    b2 = np.stack([
        om,
        -2.0 + 3.0 * t,
        1.0 - 3.0 * t,
        t,
    ], axis=-1)
    return b, b2


def _solve_1d_bspline(
    values: np.ndarray,
    end_condition: EndCondition = "not-a-knot",
) -> np.ndarray:
    """Solve 1D uniform cubic B-spline interpolation along axis 0.

    Parameters
    ----------
    values : np.ndarray
        Node values of shape ``(n_cells + 1, n_rhs)``.
    end_condition : {"not-a-knot", "natural"}
        Boundary condition at the domain ends.

    Returns
    -------
    weights : np.ndarray
        B-spline weights of shape ``(n_cells + 3, n_rhs)``, where index ``k+1``
        holds the weight centered at knot ``k`` (``k = -1 .. n_cells + 1``).
    """
    n_pts = values.shape[0]
    n_cells = n_pts - 1
    if n_cells < 4:
        raise ValueError(f"Need at least 4 cells per axis, got {n_cells}.")

    n_w = n_cells + 3
    # Banded matrix with l=4, u=4: ab[u + i - j, j] = A[i, j]
    l_bw, u_bw = 4, 4
    ab = np.zeros((l_bw + u_bw + 1, n_w), dtype=np.float64)

    # Interior rows i = 1 .. n_pts correspond to nodes j = 0 .. n_cells:
    # (1/6)*w_{j-1} + (4/6)*w_j + (1/6)*w_{j+1} = values[j]
    rows = np.arange(1, n_pts + 1)
    ab[u_bw + 1, rows - 1] = 1.0 / 6.0
    ab[u_bw, rows] = 4.0 / 6.0
    ab[u_bw - 1, rows + 1] = 1.0 / 6.0

    # End conditions at row 0 and row n_w - 1
    if end_condition == "not-a-knot":
        # w_{-1} - 4 w_0 + 6 w_1 - 4 w_2 + w_3 = 0
        left_stencil = (1.0, -4.0, 6.0, -4.0, 1.0)
        for col, coef in enumerate(left_stencil):
            ab[u_bw + 0 - col, col] = coef
        for offset, coef in enumerate(left_stencil):
            col = n_w - 5 + offset
            ab[u_bw + (n_w - 1) - col, col] = coef
    elif end_condition == "natural":
        # w_{-1} - 2 w_0 + w_1 = 0
        for col, coef in enumerate((1.0, -2.0, 1.0)):
            ab[u_bw + 0 - col, col] = coef
        for offset, coef in enumerate((1.0, -2.0, 1.0)):
            col = n_w - 3 + offset
            ab[u_bw + (n_w - 1) - col, col] = coef
    else:
        raise ValueError(
            f"Unknown end_condition '{end_condition}'; "
            "expected 'not-a-knot' or 'natural'."
        )

    rhs = np.zeros((n_w, values.shape[1]), dtype=np.float64)
    rhs[1:-1, :] = values
    return linalg.solve_banded((l_bw, u_bw), ab, rhs)


def _fit_level0(
    f0: np.ndarray,
    end_condition: EndCondition = "not-a-knot",
) -> np.ndarray:
    """Fit 2D level-0 tensor-product cubic B-spline weights.

    Parameters
    ----------
    f0 : np.ndarray
        Field values on the coarse nodes, shape ``(nx0 + 1, ny0 + 1, nfield)``.
    end_condition : {"not-a-knot", "natural"}
        Boundary condition at the domain ends.

    Returns
    -------
    w0 : np.ndarray
        Level-0 B-spline weights, shape ``(nx0 + 3, ny0 + 3, nfield)``.
    """
    nx_pts, ny_pts, nfield = f0.shape
    # Solve along x (axis 0)
    wx = _solve_1d_bspline(
        f0.reshape(nx_pts, ny_pts * nfield), end_condition=end_condition
    ).reshape(nx_pts + 2, ny_pts, nfield)
    # Solve along y (axis 1)
    wx_t = np.transpose(wx, (1, 0, 2)).reshape(ny_pts, (nx_pts + 2) * nfield)
    w_t = _solve_1d_bspline(wx_t, end_condition=end_condition).reshape(
        ny_pts + 2, nx_pts + 2, nfield
    )
    return np.ascontiguousarray(np.transpose(w_t, (1, 0, 2)))


def _build_topology(
    rlim: np.ndarray,
    zlim: np.ndarray,
    nx0: int,
    ny0: int,
    l1_points: Optional[np.ndarray],
    l2_points: Optional[np.ndarray],
    grading: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build ``root``, ``tab1``, and sorted patch coordinate lists from points.

    Parameters
    ----------
    rlim, zlim : np.ndarray
        Box limits ``(2,)`` in R and z.
    nx0, ny0 : int
        Number of coarse cells in R and z.
    l1_points : np.ndarray or None
        ``(N, 2)`` coordinates ``(R, z)`` requesting level-1 refinement.
    l2_points : np.ndarray or None
        ``(M, 2)`` coordinates ``(R, z)`` requesting level-2 refinement.
    grading : bool
        If ``True``, dilate around points near patch edges so corrections are
        active at every requested point, and enforce ``Omega_2`` to lie at
        least 3 level-1 cells inside ``Omega_1`` and the box boundary.

    Returns
    -------
    root : np.ndarray
        ``(nx0, ny0)`` int32 table of level-1 patch indices or -1.
    tab1 : np.ndarray
        ``(n1, 64)`` int32 table of global level-2 patch indices or -1.
    p1_coords : np.ndarray
        ``(n1, 2)`` int64 coarse cell coordinates ``(i0, j0)`` of L1 patches.
    p2_coords : np.ndarray
        ``(n2, 2)`` int64 level-1 cell coordinates ``(i1, j1)`` of L2 patches.
    """
    nx1, ny1 = nx0 * DIM, ny0 * DIM
    nx2, ny2 = nx1 * DIM, ny1 * DIM
    h1_r = (rlim[1] - rlim[0]) / nx1
    h1_z = (zlim[1] - zlim[0]) / ny1
    h2_r = (rlim[1] - rlim[0]) / nx2
    h2_z = (zlim[1] - zlim[0]) / ny2

    omega1 = np.zeros((nx0, ny0), dtype=bool)
    omega2_set: set[tuple[int, int]] = set()

    def _validate_points(pts: np.ndarray, name: str) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        if arr.size == 0:
            return arr.reshape(0, 2)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(
                f"'{name}' must have shape (N, 2), got {arr.shape}."
            )
        in_box = (
            (arr[:, 0] >= rlim[0]) & (arr[:, 0] <= rlim[1])
            & (arr[:, 1] >= zlim[0]) & (arr[:, 1] <= zlim[1])
        )
        if not np.all(in_box):
            raise ValueError(
                f"All points in '{name}' must lie inside "
                f"rlim={rlim.tolist()}, zlim={zlim.tolist()}."
            )
        return arr

    # Seed Omega_1 from l1_points (with optional 2-fine-cell dilation)
    if l1_points is not None:
        pts1 = _validate_points(l1_points, "l1_points")
        if pts1.shape[0] > 0:
            i1 = np.clip(
                np.floor((pts1[:, 0] - rlim[0]) / h1_r).astype(np.int64),
                0, nx1 - 1,
            )
            j1 = np.clip(
                np.floor((pts1[:, 1] - zlim[0]) / h1_z).astype(np.int64),
                0, ny1 - 1,
            )
            pad = 2 if grading else 0
            for ci, cj in zip(i1, j1):
                i0_lo = max(0, int(ci - pad) // DIM)
                i0_hi = min(nx0 - 1, int(ci + pad) // DIM)
                j0_lo = max(0, int(cj - pad) // DIM)
                j0_hi = min(ny0 - 1, int(cj + pad) // DIM)
                omega1[i0_lo:i0_hi + 1, j0_lo:j0_hi + 1] = True

    # Seed Omega_2 from l2_points (with optional 2-fine-cell dilation)
    if l2_points is not None:
        pts2 = _validate_points(l2_points, "l2_points")
        if pts2.shape[0] > 0:
            i2 = np.clip(
                np.floor((pts2[:, 0] - rlim[0]) / h2_r).astype(np.int64),
                0, nx2 - 1,
            )
            j2 = np.clip(
                np.floor((pts2[:, 1] - zlim[0]) / h2_z).astype(np.int64),
                0, ny2 - 1,
            )
            pad = 2 if grading else 0
            # With grading, L2 cells must lie >= 3 L1 cells from the box edge
            margin = 3 if grading else 0
            i1_min, i1_max = margin, nx1 - 1 - margin
            j1_min, j1_max = margin, ny1 - 1 - margin
            for ci, cj in zip(i2, j2):
                i1_lo = max(i1_min, int(ci - pad) // DIM)
                i1_hi = min(i1_max, int(ci + pad) // DIM)
                j1_lo = max(j1_min, int(cj - pad) // DIM)
                j1_hi = min(j1_max, int(cj + pad) // DIM)
                for ii in range(i1_lo, i1_hi + 1):
                    for jj in range(j1_lo, j1_hi + 1):
                        omega2_set.add((ii, jj))

    # Enforce L2-in-L1 nesting: grow Omega_1 so every L2 cell has a 3-L1-cell
    # margin inside Omega_1 (or at least its parent L0 cell if grading=False)
    nest_margin = 3 if grading else 0
    for ii, jj in omega2_set:
        i0_lo = max(0, (ii - nest_margin) // DIM)
        i0_hi = min(nx0 - 1, (ii + nest_margin) // DIM)
        j0_lo = max(0, (jj - nest_margin) // DIM)
        j0_hi = min(ny0 - 1, (jj + nest_margin) // DIM)
        omega1[i0_lo:i0_hi + 1, j0_lo:j0_hi + 1] = True

    # Order L1 patches in Morton order of (i0, j0)
    l1_i, l1_j = np.nonzero(omega1)
    n1 = l1_i.size
    root = np.full((nx0, ny0), -1, dtype=np.int32)
    if n1 > 0:
        order1 = np.argsort(_morton2d(l1_i, l1_j))
        l1_i = l1_i[order1].astype(np.int64)
        l1_j = l1_j[order1].astype(np.int64)
        p1_coords = np.column_stack((l1_i, l1_j))
        root[l1_i, l1_j] = np.arange(n1, dtype=np.int32)
    else:
        p1_coords = np.empty((0, 2), dtype=np.int64)

    # Order L2 patches by (parent L1 patch id, local Morton order)
    tab1 = np.full((n1, NCHILD), -1, dtype=np.int32)
    if omega2_set:
        p2_raw = np.array(sorted(omega2_set), dtype=np.int64)
        parent_id = root[p2_raw[:, 0] // DIM, p2_raw[:, 1] // DIM]
        loc_i = p2_raw[:, 0] % DIM
        loc_j = p2_raw[:, 1] % DIM
        loc_morton = _morton2d(loc_i, loc_j)
        order2 = np.lexsort((loc_morton, parent_id))
        p2_coords = p2_raw[order2]
        parent_id = parent_id[order2]
        loc_i = loc_i[order2]
        loc_j = loc_j[order2]
        n2 = p2_coords.shape[0]
        tab1[parent_id, loc_i * DIM + loc_j] = (
            n1 + np.arange(n2, dtype=np.int32)
        )
    else:
        p2_coords = np.empty((0, 2), dtype=np.int64)

    return root, tab1, p1_coords, p2_coords


def _find_active_knots(
    patch_coords: np.ndarray,
    nx_parent: int,
    ny_parent: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Find active level-L B-spline knot centers sparsely from patch coords.

    A knot ``(k, l)`` is active iff ``2 <= k <= 8*nx_parent - 2``,
    ``2 <= l <= 8*ny_parent - 2``, and all 16 level-L cells
    ``[k-2..k+1] x [l-2..l+1]`` belong to the union of 8x8 patches.

    Because the cell span ``(k+1) - (k-2) = 3 < 8`` crosses at most one patch
    boundary per axis, all 16 cells belong to ``Omega_L`` iff the 4 corner
    parent patches ``{(k-2)//8, (k+1)//8} x {(l-2)//8, (l+1)//8}`` exist.

    Returns
    -------
    keys : np.ndarray
        Sorted unique int64 knot keys ``k * (8*ny_parent + 1) + l``.
    coords : np.ndarray
        Active knot coordinates ``(n_active, 2)`` matching ``keys``.
    """
    if patch_coords.shape[0] == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0, 2), dtype=np.int64)

    nx_l = nx_parent * DIM
    ny_l = ny_parent * DIM
    stride_y = ny_l + 1

    # Sorted parent patch keys
    p_keys = np.sort(patch_coords[:, 0] * ny_parent + patch_coords[:, 1])

    # Candidate knots: all 9x9 corners of all patches (deduplicated)
    offs = np.arange(NPT, dtype=np.int64)
    oi, oj = np.meshgrid(offs, offs, indexing="ij")
    cand_k = (patch_coords[:, 0:1] * DIM + oi.ravel()[None, :]).ravel()
    cand_l = (patch_coords[:, 1:2] * DIM + oj.ravel()[None, :]).ravel()
    cand_keys = np.unique(cand_k * stride_y + cand_l)

    k = cand_keys // stride_y
    l = cand_keys % stride_y

    # Must be at least 2 cells inside the domain box
    in_box = (k >= 2) & (k <= nx_l - 2) & (l >= 2) & (l <= ny_l - 2)
    k = k[in_box]
    l = l[in_box]
    cand_keys = cand_keys[in_box]
    if cand_keys.size == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0, 2), dtype=np.int64)

    p_lo_x = (k - 2) // DIM
    p_hi_x = (k + 1) // DIM
    p_lo_y = (l - 2) // DIM
    p_hi_y = (l + 1) // DIM

    def _in_patches(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        q = px * ny_parent + py
        idx = np.searchsorted(p_keys, q)
        idx_clipped = np.minimum(idx, p_keys.size - 1)
        return p_keys[idx_clipped] == q

    active = (
        _in_patches(p_lo_x, p_lo_y)
        & _in_patches(p_lo_x, p_hi_y)
        & _in_patches(p_hi_x, p_lo_y)
        & _in_patches(p_hi_x, p_hi_y)
    )
    keys = cand_keys[active]
    coords = np.column_stack((k[active], l[active]))
    return keys, coords


def _solve_correction(
    active_keys: np.ndarray,
    active_coords: np.ndarray,
    ny_l: int,
    residual: np.ndarray,
) -> np.ndarray:
    """Solve the sparse SPD collocation system for level-L corrections.

    Parameters
    ----------
    active_keys : np.ndarray
        Sorted int64 keys ``k * (ny_l + 1) + l`` of shape ``(n_active,)``.
    active_coords : np.ndarray
        Knot coordinates ``(n_active, 2)``.
    ny_l : int
        Total number of level-L cells in z.
    residual : np.ndarray
        Residual values at active knots, shape ``(n_active, nfield)``.

    Returns
    -------
    dw : np.ndarray
        Correction B-spline weights, shape ``(n_active, nfield)``.
    """
    n_act = active_keys.size
    nfield = residual.shape[1]
    if n_act == 0:
        return np.empty((0, nfield), dtype=np.float64)

    stride_y = ny_l + 1
    k = active_coords[:, 0]
    l = active_coords[:, 1]
    w1d = (-1, 1.0 / 6.0), (0, 4.0 / 6.0), (1, 1.0 / 6.0)

    rows_list = []
    cols_list = []
    vals_list = []
    row_ids = np.arange(n_act, dtype=np.int64)

    for dk, wx in w1d:
        for dl, wy in w1d:
            nb_keys = (k + dk) * stride_y + (l + dl)
            pos = np.searchsorted(active_keys, nb_keys)
            pos_clip = np.minimum(pos, n_act - 1)
            hit = active_keys[pos_clip] == nb_keys
            if np.any(hit):
                rows_list.append(row_ids[hit])
                cols_list.append(pos_clip[hit])
                vals_list.append(np.full(int(np.sum(hit)), wx * wy))

    mat = sparse.csc_matrix(
        (
            np.concatenate(vals_list),
            (np.concatenate(rows_list), np.concatenate(cols_list)),
        ),
        shape=(n_act, n_act),
    )

    if n_act <= 4000:
        lu = spla.splu(mat)
        return np.asarray(lu.solve(residual), dtype=np.float64)

    dw = np.empty_like(residual)
    mat_csr = mat.tocsr()
    for f_idx in range(nfield):
        # pylint: disable=unexpected-keyword-arg
        sol, info = spla.cg(mat_csr, residual[:, f_idx], rtol=1e-14, atol=0.0)
        if info != 0:
            raise RuntimeError(
                f"CG failed to converge for field {f_idx} (info={info})."
            )
        dw[:, f_idx] = sol
    return dw


def _gather_sparse_weights(
    active_keys: np.ndarray,
    dw: np.ndarray,
    k: np.ndarray,
    l: np.ndarray,
    ny_l: int,
) -> np.ndarray:
    """Look up sparse level-L weights at arbitrary knot indices ``(k, l)``.

    Inactive knots return 0.
    """
    kb, lb = np.broadcast_arrays(k, l)
    nfield = dw.shape[1]
    out_shape = kb.shape + (nfield,)
    if active_keys.size == 0:
        return np.zeros(out_shape, dtype=np.float64)

    stride_y = ny_l + 1
    q = (kb.ravel() * stride_y + lb.ravel()).astype(np.int64)
    pos = np.searchsorted(active_keys, q)
    pos_clip = np.minimum(pos, active_keys.size - 1)
    hit = active_keys[pos_clip] == q
    out = np.zeros((q.size, nfield), dtype=np.float64)
    out[hit] = dw[pos_clip[hit]]
    return out.reshape(out_shape)


def _eval_level0_values_at_points(
    w0: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Evaluate level-0 B-spline values at points ``(u, v)`` in L0 cell units."""
    nx0 = w0.shape[0] - 3
    ny0 = w0.shape[1] - 3
    ix = np.clip(np.floor(u).astype(np.int64), 0, nx0 - 1)
    iy = np.clip(np.floor(v).astype(np.int64), 0, ny0 - 1)
    bx, _ = _cubic_bspline_basis(u - ix)  # (N, 4)
    by, _ = _cubic_bspline_basis(v - iy)  # (N, 4)

    # w0[ix + a, iy + b] for a, b in 0..3 (w0 is offset by +1)
    offs = np.arange(4, dtype=np.int64)
    w_loc = w0[
        ix[:, None, None] + offs[None, :, None],
        iy[:, None, None] + offs[None, None, :],
        :,
    ]  # (N, 4, 4, nfield)
    return np.einsum("na,nb,nabf->nf", bx, by, w_loc)


def _eval_sparse_values_at_points(
    active_keys: np.ndarray,
    dw: np.ndarray,
    nx_l: int,
    ny_l: int,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Evaluate sparse level-L B-spline values at points ``(u, v)`` in L units."""
    nfield = dw.shape[1]
    if active_keys.size == 0:
        return np.zeros((u.size, nfield), dtype=np.float64)

    ix = np.clip(np.floor(u).astype(np.int64), 0, nx_l - 1)
    iy = np.clip(np.floor(v).astype(np.int64), 0, ny_l - 1)
    bx, _ = _cubic_bspline_basis(u - ix)
    by, _ = _cubic_bspline_basis(v - iy)

    offs = np.arange(-1, 3, dtype=np.int64)
    kk = ix[:, None, None] + offs[None, :, None]
    ll = iy[:, None, None] + offs[None, None, :]
    w_loc = _gather_sparse_weights(active_keys, dw, kk, ll, ny_l)
    return np.einsum("na,nb,nabf->nf", bx, by, w_loc)


def _eval_level0_on_coarse_grid(
    w0: np.ndarray,
    hx: float,
    hy: float,
) -> np.ndarray:
    """Evaluate ``(f, f_RR, f_zz, f_RRzz)`` of L0 on the coarse nodes."""
    s_val = np.array([1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0])
    s_d2x = np.array([1.0, -2.0, 1.0]) / (hx * hx)
    s_d2y = np.array([1.0, -2.0, 1.0]) / (hy * hy)

    # Apply 1D 3-point stencils along axis 0, then axis 1
    fx = s_val[0] * w0[:-2] + s_val[1] * w0[1:-1] + s_val[2] * w0[2:]
    fxx = s_d2x[0] * w0[:-2] + s_d2x[1] * w0[1:-1] + s_d2x[2] * w0[2:]

    f = s_val[0] * fx[:, :-2] + s_val[1] * fx[:, 1:-1] + s_val[2] * fx[:, 2:]
    f_rr = (
        s_val[0] * fxx[:, :-2] + s_val[1] * fxx[:, 1:-1] + s_val[2] * fxx[:, 2:]
    )
    f_zz = (
        s_d2y[0] * fx[:, :-2] + s_d2y[1] * fx[:, 1:-1] + s_d2y[2] * fx[:, 2:]
    )
    f_rrzz = (
        s_d2y[0] * fxx[:, :-2]
        + s_d2y[1] * fxx[:, 1:-1]
        + s_d2y[2] * fxx[:, 2:]
    )
    return np.ascontiguousarray(np.stack([f, f_rr, f_zz, f_rrzz], axis=-1))


def _eval_coarse_cell_on_patches(
    w_cells: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    hx: float,
    hy: float,
) -> np.ndarray:
    """Evaluate a coarser level's 4x4 cell weights at 9x9 patch points.

    Parameters
    ----------
    w_cells : np.ndarray
        4x4 B-spline weights per patch, shape ``(n_patches, 4, 4, nfield)``.
    tx, ty : np.ndarray
        Local coordinates in ``[0, 1]`` within the coarser cell, shape
        ``(n_patches, 9)``.
    hx, hy : float
        Cell spacing of the coarser level in R and z.

    Returns
    -------
    out : np.ndarray
        ``(f, f_RR, f_zz, f_RRzz)`` of shape ``(n_patches, 9, 9, nfield, 4)``.
    """
    bx, bxx = _cubic_bspline_basis(tx)  # (n_patches, 9, 4)
    by, byy = _cubic_bspline_basis(ty)  # (n_patches, 9, 4)
    ihx2 = 1.0 / (hx * hx)
    ihy2 = 1.0 / (hy * hy)

    # Contract over axis a (x-weights) first for efficiency
    tx_val = np.einsum("pia,pabf->pibf", bx, w_cells)
    tx_d2 = np.einsum("pia,pabf->pibf", bxx, w_cells) * ihx2

    f = np.einsum("pjb,pibf->pijf", by, tx_val)
    f_rr = np.einsum("pjb,pibf->pijf", by, tx_d2)
    f_zz = np.einsum("pjb,pibf->pijf", byy, tx_val) * ihy2
    f_rrzz = np.einsum("pjb,pibf->pijf", byy, tx_d2) * ihy2
    return np.stack([f, f_rr, f_zz, f_rrzz], axis=-1)


def _eval_self_level_on_patches(
    active_keys: np.ndarray,
    dw: np.ndarray,
    patch_coords: np.ndarray,
    ny_l: int,
    hx: float,
    hy: float,
) -> np.ndarray:
    """Evaluate a level's own sparse weights at its patches' 9x9 corners."""
    n_p = patch_coords.shape[0]
    nfield = dw.shape[1]
    if n_p == 0 or active_keys.size == 0:
        return np.zeros((n_p, NPT, NPT, nfield, 4), dtype=np.float64)

    # Each 9x9 patch needs an 11x11 stencil of weights: [-1 .. 9]
    offs = np.arange(-1, NPT + 1, dtype=np.int64)
    kk = patch_coords[:, 0, None, None] * DIM + offs[None, :, None]
    ll = patch_coords[:, 1, None, None] * DIM + offs[None, None, :]
    w_pad = _gather_sparse_weights(active_keys, dw, kk, ll, ny_l)

    s_val = np.array([1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0])
    s_d2x = np.array([1.0, -2.0, 1.0]) / (hx * hx)
    s_d2y = np.array([1.0, -2.0, 1.0]) / (hy * hy)

    fx = (
        s_val[0] * w_pad[:, :-2]
        + s_val[1] * w_pad[:, 1:-1]
        + s_val[2] * w_pad[:, 2:]
    )
    fxx = (
        s_d2x[0] * w_pad[:, :-2]
        + s_d2x[1] * w_pad[:, 1:-1]
        + s_d2x[2] * w_pad[:, 2:]
    )

    f = (
        s_val[0] * fx[:, :, :-2]
        + s_val[1] * fx[:, :, 1:-1]
        + s_val[2] * fx[:, :, 2:]
    )
    f_rr = (
        s_val[0] * fxx[:, :, :-2]
        + s_val[1] * fxx[:, :, 1:-1]
        + s_val[2] * fxx[:, :, 2:]
    )
    f_zz = (
        s_d2y[0] * fx[:, :, :-2]
        + s_d2y[1] * fx[:, :, 1:-1]
        + s_d2y[2] * fx[:, :, 2:]
    )
    f_rrzz = (
        s_d2y[0] * fxx[:, :, :-2]
        + s_d2y[1] * fxx[:, :, 1:-1]
        + s_d2y[2] * fxx[:, :, 2:]
    )
    return np.stack([f, f_rr, f_zz, f_rrzz], axis=-1)


def wrap_gridded_fields(
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    fields: list[np.ndarray],
) -> TargetFunc:
    """Wrap tabulated 2D fields on ``(rgrid, zgrid)`` into a callable target.

    Uses bicubic ``RectBivariateSpline(kx=3, ky=3, s=0)`` per field.

    Parameters
    ----------
    rgrid : np.ndarray
        1D strictly increasing grid in R, shape ``(nr,)``.
    zgrid : np.ndarray
        1D strictly increasing grid in z, shape ``(nz,)``.
    fields : list[np.ndarray]
        List of 2D arrays, each of shape ``(nr, nz)``.

    Returns
    -------
    target : callable
        ``target(r, z, dr=0, dz=0) -> np.ndarray`` of shape
        ``(*r.shape, len(fields))``, where ``dr`` and ``dz`` are the orders of
        the derivatives with respect to R and z.
    """
    splines = [
        RectBivariateSpline(rgrid, zgrid, np.asarray(f, dtype=np.float64),
                            kx=3, ky=3, s=0)
        for f in fields
    ]

    def _target(
            r: np.ndarray, z: np.ndarray, dr: int = 0, dz: int = 0,
            ) -> np.ndarray:
        r_arr = np.asarray(r, dtype=np.float64)
        z_arr = np.asarray(z, dtype=np.float64)
        out = np.empty(r_arr.shape + (len(splines),), dtype=np.float64)
        r_flat = r_arr.ravel()
        z_flat = z_arr.ravel()
        for idx, spl in enumerate(splines):
            out[..., idx] = spl.ev(
                r_flat, z_flat, dx=dr, dy=dz
            ).reshape(r_arr.shape)
        return out

    return _target


# pylint: disable=too-many-arguments, too-many-locals
def build_quadtree2d(
    target: TargetFunc,
    rlim: np.ndarray,
    zlim: np.ndarray,
    nx0: int,
    ny0: int,
    l1_points: Optional[np.ndarray] = None,
    l2_points: Optional[np.ndarray] = None,
    end_condition: EndCondition = "not-a-knot",
    grading: bool = True,
) -> Quadtree2DData:
    """Build a C2-continuous 2D compact-spline quadtree from a target function.

    Parameters
    ----------
    target : callable
        Function ``target(r, z)`` returning an array of shape
        ``(*r.shape, nfield)`` in float64.
    rlim : np.ndarray
        Box limits ``(rmin, rmax)`` in R.
    zlim : np.ndarray
        Box limits ``(zmin, zmax)`` in z.
    nx0 : int
        Number of coarse cells in R (>= 4).
    ny0 : int
        Number of coarse cells in z (>= 4).
    l1_points : np.ndarray, *optional*
        ``(N, 2)`` array of ``(R, z)`` points requesting L1 refinement.
    l2_points : np.ndarray, *optional*
        ``(M, 2)`` array of ``(R, z)`` points requesting L2 refinement.
    end_condition : {"not-a-knot", "natural"}, *optional*
        End condition for the level-0 cubic spline. Default ``"not-a-knot"``.
    grading : bool, *optional*
        Enforce dilation around points near patch edges and 3-cell nesting of
        L2 inside L1. Default ``True``.

    Returns
    -------
    data : Quadtree2DData
        Named tuple ``(root, tab1, c0, cn)`` ready for ``BfieldQuadtree2D``.
    """
    rlim = np.asarray(rlim, dtype=np.float64)
    zlim = np.asarray(zlim, dtype=np.float64)
    if nx0 < 4 or ny0 < 4:
        raise ValueError(f"nx0 and ny0 must be >= 4, got ({nx0}, {ny0}).")
    if rlim[0] <= 0.0 or rlim[1] <= rlim[0]:
        raise ValueError(f"Invalid rlim={rlim.tolist()}: need 0 < rmin < rmax.")
    if zlim[1] <= zlim[0]:
        raise ValueError(f"Invalid zlim={zlim.tolist()}: need zmin < zmax.")

    # 1. Build patch topology (root, tab1)
    root, tab1, p1_coords, p2_coords = _build_topology(
        rlim, zlim, nx0, ny0, l1_points, l2_points, grading=grading
    )
    n1 = p1_coords.shape[0]
    n2 = p2_coords.shape[0]

    # Grid spacings per level
    h0_r = (rlim[1] - rlim[0]) / nx0
    h0_z = (zlim[1] - zlim[0]) / ny0
    h1_r, h1_z = h0_r / DIM, h0_z / DIM
    h2_r, h2_z = h1_r / DIM, h1_z / DIM
    nx1, ny1 = nx0 * DIM, ny0 * DIM
    ny2 = ny1 * DIM

    # 2. Fit level 0
    r0 = np.linspace(rlim[0], rlim[1], nx0 + 1)
    z0 = np.linspace(zlim[0], zlim[1], ny0 + 1)
    rr0, zz0 = np.meshgrid(r0, z0, indexing="ij")
    f0 = np.asarray(target(rr0, zz0), dtype=np.float64)
    if f0.ndim == 2:
        f0 = f0[..., None]
    nfield = f0.shape[2]
    w0 = _fit_level0(f0, end_condition=end_condition)

    # 3. Fit level 1 corrections
    keys1, coords1 = _find_active_knots(p1_coords, nx0, ny0)
    if keys1.size > 0:
        r_a1 = rlim[0] + coords1[:, 0] * h1_r
        z_a1 = zlim[0] + coords1[:, 1] * h1_z
        f_a1 = np.asarray(target(r_a1, z_a1), dtype=np.float64)
        if f_a1.ndim == 1:
            f_a1 = f_a1[:, None]
        s0_a1 = _eval_level0_values_at_points(
            w0, coords1[:, 0] / DIM, coords1[:, 1] / DIM
        )
        dw1 = _solve_correction(keys1, coords1, ny1, f_a1 - s0_a1)
    else:
        dw1 = np.empty((0, nfield), dtype=np.float64)

    # 4. Fit level 2 corrections
    keys2, coords2 = _find_active_knots(p2_coords, nx1, ny1)
    if keys2.size > 0:
        r_a2 = rlim[0] + coords2[:, 0] * h2_r
        z_a2 = zlim[0] + coords2[:, 1] * h2_z
        f_a2 = np.asarray(target(r_a2, z_a2), dtype=np.float64)
        if f_a2.ndim == 1:
            f_a2 = f_a2[:, None]
        s0_a2 = _eval_level0_values_at_points(
            w0, coords2[:, 0] / (DIM * DIM), coords2[:, 1] / (DIM * DIM)
        )
        s1_a2 = _eval_sparse_values_at_points(
            keys1, dw1, nx1, ny1, coords2[:, 0] / DIM, coords2[:, 1] / DIM
        )
        dw2 = _solve_correction(keys2, coords2, ny2, f_a2 - s0_a2 - s1_a2)
    else:
        dw2 = np.empty((0, nfield), dtype=np.float64)

    # 5. Evaluate compact-spline corner data (f, f_RR, f_zz, f_RRzz) directly
    #    per level using each level's own spacing, then sum.
    c0 = _eval_level0_on_coarse_grid(w0, h0_r, h0_z)

    cn = np.empty((n1 + n2, NPT, NPT, nfield, 4), dtype=np.float64)
    offs4 = np.arange(4, dtype=np.int64)
    offs4_s = np.arange(-1, 3, dtype=np.int64)
    t_patch = np.linspace(0.0, 1.0, NPT)

    # Level-1 patches: S_0 + S_1
    if n1 > 0:
        w0_p1 = w0[
            p1_coords[:, 0, None, None] + offs4[None, :, None],
            p1_coords[:, 1, None, None] + offs4[None, None, :],
            :,
        ]
        t_p1 = np.broadcast_to(t_patch, (n1, NPT))
        cn[:n1] = (
            _eval_coarse_cell_on_patches(w0_p1, t_p1, t_p1, h0_r, h0_z)
            + _eval_self_level_on_patches(
                keys1, dw1, p1_coords, ny1, h1_r, h1_z
            )
        )

    # Level-2 patches: S_0 + S_1 + S_2
    if n2 > 0:
        p2_i0 = p2_coords[:, 0] // DIM
        p2_j0 = p2_coords[:, 1] // DIM
        p2_li = p2_coords[:, 0] % DIM
        p2_lj = p2_coords[:, 1] % DIM

        w0_p2 = w0[
            p2_i0[:, None, None] + offs4[None, :, None],
            p2_j0[:, None, None] + offs4[None, None, :],
            :,
        ]
        tx0_p2 = (p2_li[:, None] + t_patch[None, :]) / DIM
        ty0_p2 = (p2_lj[:, None] + t_patch[None, :]) / DIM
        c_l0 = _eval_coarse_cell_on_patches(w0_p2, tx0_p2, ty0_p2, h0_r, h0_z)

        kk1 = p2_coords[:, 0, None, None] + offs4_s[None, :, None]
        ll1 = p2_coords[:, 1, None, None] + offs4_s[None, None, :]
        w1_p2 = _gather_sparse_weights(keys1, dw1, kk1, ll1, ny1)
        t_p2 = np.broadcast_to(t_patch, (n2, NPT))
        c_l1 = _eval_coarse_cell_on_patches(w1_p2, t_p2, t_p2, h1_r, h1_z)

        c_l2 = _eval_self_level_on_patches(
            keys2, dw2, p2_coords, ny2, h2_r, h2_z
        )
        cn[n1:] = c_l0 + c_l1 + c_l2

    return Quadtree2DData(root=root, tab1=tab1, c0=c0, cn=cn)


TOLERANCES = {"psi": 1e-6, "b": 1e-5, "jac": 1e-4}
"""Default maximum errors of :func:`build_quadtree2d_adaptive`.

``psi``: abs(delta psi) / abs(psi_sep - psi_axis).
``b``: abs(delta B) / abs(B).
``jac``: 1 m * abs(delta grad B) / abs(B).
"""

_GAUSS2 = 0.5 + np.array([-0.5, 0.5]) / np.sqrt(3.0)
# Halving the grid spacing divides the error of a cubic spline by 16, 8 and 4
# for the values, first and second derivatives, which psi, B and grad B are
_HALVING_DIVISOR = np.array([15.0, 7.0, 3.0])


def field_quantities(
        target: TargetFunc, r: np.ndarray, z: np.ndarray,
        ) -> dict[str, np.ndarray]:
    """Evaluate psi, B and its R and z derivatives as the C code computes them.

    Parameters
    ----------
    target : callable
        ``target(r, z, dr, dz)`` returning the fields
        ``(psi - psi_axis, F = R*Bphi[, residual B_R, B_z])`` or their
        derivatives, as returned by :func:`wrap_gridded_fields`.
    r, z : np.ndarray
        Query points ``(n,)``.

    Returns
    -------
    quantities : dict
        ``"psi"`` (n,), ``"b"`` (n, 3) as ``(B_R, B_phi, B_z)`` and ``"jac"``
        (n, 6) as ``(dB_R/dR, dB_R/dz, dB_phi/dR, dB_phi/dz, dB_z/dR,
        dB_z/dz)``.
    """
    f = {
        (i, j): target(r, z, dr=i, dz=j)
        for i, j in ((0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1))
    }
    psi_r, psi_z = f[1, 0][:, 0], f[0, 1][:, 0]
    b = np.stack([-psi_z / r, f[0, 0][:, 1] / r, psi_r / r], axis=-1)
    jac = np.stack([
        psi_z / r**2 - f[1, 1][:, 0] / r,
        -f[0, 2][:, 0] / r,
        f[1, 0][:, 1] / r - f[0, 0][:, 1] / r**2,
        f[0, 1][:, 1] / r,
        -psi_r / r**2 + f[2, 0][:, 0] / r,
        f[1, 1][:, 0] / r,
    ], axis=-1)
    if f[0, 0].shape[-1] == 4:
        b[:, 0] += f[0, 0][:, 2]
        b[:, 2] += f[0, 0][:, 3]
        jac[:, 0] += f[1, 0][:, 2]
        jac[:, 1] += f[0, 1][:, 2]
        jac[:, 4] += f[1, 0][:, 3]
        jac[:, 5] += f[0, 1][:, 3]
    return {"psi": f[0, 0][:, 0], "b": b, "jac": jac}


def _errors(
        quantities: dict[str, np.ndarray],
        reference: dict[str, np.ndarray],
        psinorm: float,
        ) -> np.ndarray:
    """Return the errors ``(n, 3)`` of psi, B and grad B (see TOLERANCES)."""
    bnorm = np.linalg.norm(reference["b"], axis=-1)
    return np.stack([
        np.abs(quantities["psi"] - reference["psi"]) / psinorm,
        np.linalg.norm(quantities["b"] - reference["b"], axis=-1) / bnorm,
        np.linalg.norm(quantities["jac"] - reference["jac"], axis=-1) / bnorm,
    ], axis=-1)


def estimate_input_accuracy(
        rgrid: np.ndarray,
        zgrid: np.ndarray,
        fields: list[np.ndarray],
        nx0: int,
        ny0: int,
        psinorm: float,
        ) -> np.ndarray:
    """Estimate how accurately the interpolant of gridded fields represents
    the true field, for each coarse cell.

    The fields are also interpolated from every other grid point, and the two
    interpolants are compared. Halving the grid spacing reduces the error of a
    cubic spline by known factors, from which the error of the full grid
    follows.

    Parameters
    ----------
    rgrid, zgrid : np.ndarray
        Uniform grids of the fields, which also span the box of the tree.
    fields : list[np.ndarray]
        ``(psi - psi_axis, F[, residual B_R, B_z])`` on the grid.
    nx0, ny0 : int
        Number of coarse cells in R and z.
    psinorm : float
        Normalization of the psi error, ``abs(psi_sep - psi_axis)``.

    Returns
    -------
    accuracy : np.ndarray
        Estimated errors ``(nx0, ny0, 3)`` of psi, B and grad B (normalized as
        in TOLERANCES), or zero where the grid is too small to tell.
    """
    accuracy = np.zeros((nx0, ny0, 3))
    if rgrid.size < 7 or zgrid.size < 7:
        return accuracy
    full = wrap_gridded_fields(rgrid, zgrid, fields)
    half = wrap_gridded_fields(
        rgrid[::2], zgrid[::2], [f[::2, ::2] for f in fields]
    )

    # The errors of the derivatives are smallest at the grid points, so the
    # interpolants are compared at the grid points and midway between them,
    # within the range of the half grid
    r, z = (
        np.linspace(g[0], g[n], 2 * n + 1)
        for g, n in ((rgrid, 2 * ((rgrid.size - 1) // 2)),
                     (zgrid, 2 * ((zgrid.size - 1) // 2)))
    )
    r, z = (x.ravel() for x in np.meshgrid(r, z, indexing="ij"))
    error = _errors(
        field_quantities(half, r, z), field_quantities(full, r, z), psinorm
    ) / _HALVING_DIVISOR

    i0 = np.clip(
        ((r - rgrid[0]) / (rgrid[-1] - rgrid[0]) * nx0).astype(np.int64),
        0, nx0 - 1,
    )
    j0 = np.clip(
        ((z - zgrid[0]) / (zgrid[-1] - zgrid[0]) * ny0).astype(np.int64),
        0, ny0 - 1,
    )
    np.maximum.at(accuracy, (i0, j0), error)
    return accuracy


def _leaf_cells(root: np.ndarray, tab1: np.ndarray) -> np.ndarray:
    """Return the leaf cells as rows ``(level, x, y)``, where ``(x, y)`` is the
    lower corner in units of the coarse cell size."""
    n1 = tab1.shape[0]
    i0, j0 = np.nonzero(root < 0)
    cells = [np.column_stack((np.zeros(i0.size), i0, j0))]

    i0, j0 = np.nonzero(root >= 0)
    sub = tab1[root[i0, j0]]
    p, k = np.nonzero(sub < 0)
    cells.append(np.column_stack((
        np.ones(p.size), i0[p] + (k // DIM) / DIM, j0[p] + (k % DIM) / DIM,
    )))

    p, k = np.nonzero(sub >= n1)
    k2 = np.arange(NCHILD)
    x = (i0[p] + (k // DIM) / DIM)[:, None] + (k2 // DIM)[None, :] / DIM**2
    y = (j0[p] + (k % DIM) / DIM)[:, None] + (k2 % DIM)[None, :] / DIM**2
    cells.append(np.column_stack((
        np.full(x.size, 2.0), x.ravel(), y.ravel(),
    )))
    return np.concatenate(cells)


def _sample_points(
        cells: np.ndarray,
        nsub0: tuple[int, int],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sample points ``(x, y)`` in coarse-cell units and the index of
    the cell of each point.

    Each cell is sampled at its corners, edge midpoints and 2x2 Gauss points.
    Coarse cells are also sampled at ``nsub0`` subdivisions per axis, so that
    the input data is sampled at its own resolution.
    """
    xs, ys, ids = [], [], []
    for level in range(MAX_ZOOM + 1):
        idx = np.nonzero(cells[:, 0] == level)[0]
        if idx.size == 0:
            continue
        nsub = nsub0 if level == 0 else (2, 2)
        tx, ty = (
            np.union1d(np.linspace(0.0, 1.0, n + 1), _GAUSS2) for n in nsub
        )
        tx, ty = np.meshgrid(tx, ty, indexing="ij")
        size = float(DIM) ** -level
        xs.append((cells[idx, 1, None] + size * tx.ravel()[None, :]).ravel())
        ys.append((cells[idx, 2, None] + size * ty.ravel()[None, :]).ravel())
        ids.append(np.repeat(idx, tx.size))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)


def _refinement(
        cells: np.ndarray,
        root: np.ndarray,
        tab1: np.ndarray,
        max_zoom: int,
        ) -> tuple[list, list, list]:
    """Decide how to refine each cell.

    Returns, for each cell, a list of coarse cells to refine to level 1, a list
    of level-1 cells to refine to level 2 (both as integer index pairs in
    their level), and the reason if the cell cannot be refined further.

    Within 3 cells of an inner edge of a refined region, a finer level corrects
    the field only partly, so there the region is widened instead.
    """
    nx0, ny0 = root.shape
    nx1, ny1 = nx0 * DIM, ny0 * DIM
    n1 = tab1.shape[0]

    def in_omega2(i1: int, j1: int) -> bool:
        p = root[i1 // DIM, j1 // DIM]
        return p >= 0 and tab1[p, (i1 % DIM) * DIM + j1 % DIM] >= n1

    def l2_allowed(i1: int, j1: int) -> bool:
        return 3 <= i1 <= nx1 - 4 and 3 <= j1 <= ny1 - 4

    near = [(di, dj) for di in range(-3, 4) for dj in range(-3, 4)]
    to_l1, to_l2, reasons = [], [], []
    for level, x, y in cells:
        add1, add2, reason = [], [], None
        if level == 0:
            if max_zoom >= 1:
                add1.append((int(x), int(y)))
            else:
                reason = "max zoom"
        elif level == 1:
            i1, j1 = int(round(x * DIM)), int(round(y * DIM))
            add1 = sorted({
                ((i1 + di) // DIM, (j1 + dj) // DIM) for di, dj in near
                if 0 <= i1 + di < nx1 and 0 <= j1 + dj < ny1
                and root[(i1 + di) // DIM, (j1 + dj) // DIM] < 0
            })
            if not add1:
                if max_zoom < 2:
                    reason = "max zoom"
                elif not l2_allowed(i1, j1):
                    reason = "box edge"
                else:
                    add2.append((i1, j1))
        else:
            i2, j2 = int(round(x * DIM**2)), int(round(y * DIM**2))
            near1 = {
                ((i2 + di) // DIM, (j2 + dj) // DIM) for di, dj in near
                if 0 <= i2 + di < nx1 * DIM and 0 <= j2 + dj < ny1 * DIM
            }
            add2 = sorted(
                c for c in near1 if not in_omega2(*c) and l2_allowed(*c)
            )
            if not add2:
                reason = (
                    "box edge" if any(not in_omega2(*c) for c in near1)
                    else "max zoom"
                )
        to_l1.append(add1)
        to_l2.append(add2)
        reasons.append(reason)
    return to_l1, to_l2, reasons


# pylint: disable=too-many-arguments, too-many-locals
def build_quadtree2d_adaptive(
    target: TargetFunc,
    rlim: np.ndarray,
    zlim: np.ndarray,
    nx0: int,
    ny0: int,
    evaluate_tree: Callable[
        [Quadtree2DData, np.ndarray, np.ndarray], dict[str, np.ndarray]
    ],
    psinorm: float,
    accuracy: Optional[np.ndarray] = None,
    tolerances: Optional[dict[str, float]] = None,
    l1_points: Optional[np.ndarray] = None,
    l2_points: Optional[np.ndarray] = None,
    max_zoom: int = MAX_ZOOM,
    input_step: Optional[tuple[float, float]] = None,
    end_condition: EndCondition = "not-a-knot",
    max_passes: int = 10,
) -> tuple[Quadtree2DData, dict]:
    """Build a quadtree refined wherever its error exceeds the tolerance.

    Each pass builds the tree with :func:`build_quadtree2d`, compares it with
    the target in every leaf cell, and refines the cells whose error exceeds
    half the tolerance. The passes end when no cell needs refining or none can
    be refined further.

    Parameters
    ----------
    target : callable
        ``target(r, z, dr, dz)`` returning ``(psi - psi_axis, F[, residual
        B_R, B_z])`` or their derivatives (see :func:`wrap_gridded_fields`).
    rlim, zlim : np.ndarray
        Box limits.
    nx0, ny0 : int
        Number of coarse cells in R and z.
    evaluate_tree : callable
        ``evaluate_tree(tree, r, z)`` returning the quantities of the tree as
        :func:`field_quantities` does, with psi relative to psi_axis.
    psinorm : float
        Normalization of the psi error, ``abs(psi_sep - psi_axis)``.
    accuracy : np.ndarray, *optional*
        Accuracy of the target ``(nx0, ny0, 3)`` from
        :func:`estimate_input_accuracy`. The tolerance in each coarse cell is
        at least twice this.
    tolerances : dict, *optional*
        Maximum errors, with keys and defaults as in :data:`TOLERANCES`.
    l1_points, l2_points : np.ndarray, *optional*
        ``(N, 2)`` points ``(R, z)`` refined to level 1 or 2 regardless of
        the error.
    max_zoom : int, *optional*
        Finest level that may be used (0, 1 or 2).
    input_step : tuple, *optional*
        Grid spacing ``(dR, dz)`` of the target data, used to sample coarse
        cells at the resolution of the data.
    end_condition : {"not-a-knot", "natural"}, *optional*
        End condition for the level-0 cubic spline.
    max_passes : int, *optional*
        Maximum number of passes.

    Returns
    -------
    tree : Quadtree2DData
        The refined tree.
    report : dict
        ``"passes"``, ``"n1"``, ``"n2"``, ``"memory"`` (bytes),
        ``"max_error"`` (per level, the largest error of each quantity),
        ``"limited_by_input"`` (number of coarse cells whose tolerance was
        raised to the accuracy of the input), and ``"unmet"``: the cells whose
        error exceeds their tolerance, each as a dict with ``"level"``,
        ``"r"``, ``"z"``, ``"quantity"``, ``"error"``, ``"tolerance"`` and
        ``"reason"`` (``"max zoom"``, ``"box edge"`` or ``"pass limit"``).
    """
    rlim = np.asarray(rlim, dtype=np.float64)
    zlim = np.asarray(zlim, dtype=np.float64)
    h0 = np.array([(rlim[1] - rlim[0]) / nx0, (zlim[1] - zlim[0]) / ny0])
    lo = np.array([rlim[0], zlim[0]])
    tol = np.array([
        (tolerances or {}).get(k, v) for k, v in TOLERANCES.items()
    ])
    if accuracy is None:
        accuracy = np.zeros((nx0, ny0, 3))
    cell_tol = np.maximum(tol, 2 * accuracy)
    nsub0 = (2, 2) if input_step is None else tuple(
        max(2, int(np.ceil(2 * h / s))) for h, s in zip(h0, input_step)
    )

    def as_set(points):
        if points is None:
            return set()
        return {tuple(p) for p in np.asarray(points).reshape(-1, 2)}

    points1, points2 = as_set(l1_points), as_set(l2_points)
    for npass in range(1, max_passes + 1):
        tree = build_quadtree2d(
            target, rlim, zlim, nx0, ny0,
            np.array(sorted(points1)).reshape(-1, 2),
            np.array(sorted(points2)).reshape(-1, 2),
            end_condition=end_condition,
        )
        cells = _leaf_cells(tree.root, tree.tab1)
        x, y, ids = _sample_points(cells, nsub0)
        r, z = lo[0] + x * h0[0], lo[1] + y * h0[1]
        error = _errors(
            evaluate_tree(tree, r, z), field_quantities(target, r, z), psinorm,
        )
        cell_error = np.zeros((cells.shape[0], 3))
        np.maximum.at(cell_error, ids, error)
        tol_of_cell = cell_tol[
            np.minimum(cells[:, 1].astype(np.int64), nx0 - 1),
            np.minimum(cells[:, 2].astype(np.int64), ny0 - 1),
        ]

        flagged = np.nonzero(np.any(cell_error > 0.5 * tol_of_cell, axis=1))[0]
        to_l1, to_l2, reasons = _refinement(
            cells[flagged], tree.root, tree.tab1, max_zoom
        )
        # Refine at the centres of the requested cells
        new1 = {
            tuple(lo + (np.array(c) + 0.5) * h0)
            for cs in to_l1 for c in cs
        } - points1
        new2 = {
            tuple(lo + (np.array(c) + 0.5) * h0 / DIM)
            for cs in to_l2 for c in cs
        } - points2
        if not new1 and not new2 or npass == max_passes:
            break
        points1 |= new1
        points2 |= new2

    reason_of = dict(zip(flagged, reasons))
    unmet = []
    for c in np.nonzero(np.any(cell_error > tol_of_cell, axis=1))[0]:
        q = int(np.argmax(cell_error[c] / tol_of_cell[c]))
        unmet.append({
            "level": int(cells[c, 0]),
            "r": lo[0] + (cells[c, 1] + 0.5 * DIM ** -cells[c, 0]) * h0[0],
            "z": lo[1] + (cells[c, 2] + 0.5 * DIM ** -cells[c, 0]) * h0[1],
            "quantity": list(TOLERANCES)[q],
            "error": cell_error[c, q],
            "tolerance": tol_of_cell[c, q],
            "reason": reason_of.get(c) or "pass limit",
        })
    report = {
        "passes": npass,
        "n1": tree.tab1.shape[0],
        "n2": tree.cn.shape[0] - tree.tab1.shape[0],
        "memory": sum(a.nbytes for a in tree),
        "max_error": {
            level: dict(zip(
                TOLERANCES, cell_error[cells[:, 0] == level].max(axis=0)
            ))
            for level in range(MAX_ZOOM + 1) if np.any(cells[:, 0] == level)
        },
        "limited_by_input": int(np.sum(np.any(cell_tol > tol, axis=-1))),
        "unmet": unmet,
    }
    return tree, report
