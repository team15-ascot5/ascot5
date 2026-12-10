"""Tests for BfieldQuadtree2D and the HB-spline quadtree builder."""

import ctypes as ct

import numpy as np
import pytest
import unyt
from numpy.ctypeslib import ndpointer

from a5py.libascot import BQuadtree2D, LIBASCOT, init_fun
from a5py.physlib.quadtree2d import (
    DIM,
    build_quadtree2d,
    estimate_input_accuracy,
    field_quantities,
    wrap_gridded_fields,
)
from a5py.engine.interpolate import evaluate
from a5py.templates import GriddedBfieldToQuadtree

init_fun(
    "BQuadtree2D_init",
    ct.POINTER(BQuadtree2D),
    *(5 * [ct.c_size_t]),
    *(2 * [ndpointer(ct.c_double)]),
    *(2 * [ndpointer(ct.c_int)]),
    *(2 * [ndpointer(ct.c_double)]),
)
init_fun(
    "BQuadtree2D_eval_f_ddf",
    ndpointer(ct.c_double),
    ct.POINTER(BQuadtree2D),
    ct.c_double,
    ct.c_double,
    restype=ct.c_int,
)


def _eval_c_quadtree(
    root: np.ndarray,
    tab1: np.ndarray,
    c0: np.ndarray,
    cn: np.ndarray,
    rlim: np.ndarray,
    zlim: np.ndarray,
    r: np.ndarray,
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a Quadtree2D directly using libascot's BQuadtree2D_eval_f_ddf."""
    root_c = np.ascontiguousarray(root, dtype=np.intc)
    tab1_c = np.ascontiguousarray(tab1, dtype=np.intc)
    c0_c = np.ascontiguousarray(c0, dtype=np.float64)
    cn_c = np.ascontiguousarray(cn, dtype=np.float64)
    rlim_c = np.ascontiguousarray(rlim, dtype=np.float64)
    zlim_c = np.ascontiguousarray(zlim, dtype=np.float64)

    n1 = tab1_c.shape[0]
    n2 = cn_c.shape[0] - n1
    nfield = c0_c.shape[2]

    ctree = BQuadtree2D()
    LIBASCOT.BQuadtree2D_init(
        ct.byref(ctree),
        root_c.shape[0],
        root_c.shape[1],
        nfield,
        n1,
        n2,
        rlim_c,
        zlim_c,
        root_c,
        tab1_c,
        c0_c,
        cn_c,
    )

    r_b, z_b = np.broadcast_arrays(
        np.asarray(r, dtype=np.float64), np.asarray(z, dtype=np.float64)
    )
    rf = r_b.ravel()
    zf = z_b.ravel()
    out = np.empty((rf.size, nfield, 6), dtype=np.float64)
    err = np.empty(rf.size, dtype=bool)
    buf = np.empty(nfield * 6, dtype=np.float64)
    for idx in range(rf.size):
        err[idx] = bool(
            LIBASCOT.BQuadtree2D_eval_f_ddf(
                buf, ct.byref(ctree), float(rf[idx]), float(zf[idx])
            )
        )
        out[idx] = buf.reshape(nfield, 6)
    return out.reshape(r_b.shape + (nfield, 6)), err.reshape(r_b.shape)


def _bicubic_target(r: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Exact bicubic polynomial (2 fields) with known derivatives."""
    x = r - 6.0
    y = z + 0.3
    f0 = (
        1.5
        + 0.4 * x - 0.7 * y
        + 0.2 * x**2 - 0.5 * x * y + 0.3 * y**2
        + 0.1 * x**3 - 0.2 * x**2 * y + 0.15 * x * y**2 - 0.08 * y**3
    )
    f1 = (
        30.0
        - 0.3 * x + 0.2 * y
        + 0.05 * x**2 + 0.1 * x * y - 0.04 * y**2
        - 0.02 * x**3 + 0.03 * x * y**2 + 0.01 * y**3
    )
    return np.stack([f0, f1], axis=-1)


def _bicubic_exact_derivs(r: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Exact (f, f_R, f_z, f_RR, f_zz, f_Rz) for _bicubic_target."""
    x = r - 6.0
    y = z + 0.3
    f0 = _bicubic_target(r, z)

    f0_r = (
        0.4 + 0.4 * x - 0.5 * y
        + 0.3 * x**2 - 0.4 * x * y + 0.15 * y**2
    )
    f0_z = (
        -0.7 - 0.5 * x + 0.6 * y
        - 0.2 * x**2 + 0.3 * x * y - 0.24 * y**2
    )
    f0_rr = 0.4 + 0.6 * x - 0.4 * y
    f0_zz = 0.6 + 0.3 * x - 0.48 * y
    f0_rz = -0.5 - 0.4 * x + 0.3 * y

    f1_r = -0.3 + 0.1 * x + 0.1 * y - 0.06 * x**2 + 0.03 * y**2
    f1_z = 0.2 + 0.1 * x - 0.08 * y + 0.06 * x * y + 0.03 * y**2
    f1_rr = 0.1 - 0.12 * x
    f1_zz = -0.08 + 0.06 * x + 0.06 * y
    f1_rz = 0.1 + 0.06 * y

    out = np.empty(r.shape + (2, 6), dtype=np.float64)
    out[..., 0, :] = np.stack([f0[..., 0], f0_r, f0_z, f0_rr, f0_zz, f0_rz], axis=-1)
    out[..., 1, :] = np.stack([f0[..., 1], f1_r, f1_z, f1_rr, f1_zz, f1_rz], axis=-1)
    return out


def _localized_target(r: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Smooth Solov'ev-like background + sharp localized Gaussian feature."""
    psi_bg = 0.5 * ((r - 6.2) ** 2 + 0.7 * z**2)
    bump = 0.05 * np.exp(-((r - 5.5) ** 2 + (z - 0.4) ** 2) / (0.12**2))
    f_tor = 32.0 + 0.2 * np.tanh((r - 5.5) / 0.15) * np.cos(z)
    return np.stack([psi_bg + bump, f_tor], axis=-1)


def test_bicubic_polynomial_exactness():
    """Bicubic polynomials are reproduced to machine precision across L0/L1/L2."""
    rlim = np.array([4.0, 8.0])
    zlim = np.array([-2.0, 2.0])
    l1_pts = np.array([[5.1, -0.4], [6.8, 0.9]])
    l2_pts = np.array([[6.0, 0.0], [5.5, 0.25]])

    tree = build_quadtree2d(
        target=_bicubic_target,
        rlim=rlim,
        zlim=zlim,
        nx0=7,
        ny0=9,
        l1_points=l1_pts,
        l2_points=l2_pts,
        end_condition="not-a-knot",
        grading=True,
    )
    assert np.any(tree.root >= 0)
    assert np.any(tree.tab1 >= 0)

    rng = np.random.default_rng(42)
    rq = rng.uniform(rlim[0], rlim[1], size=2000)
    zq = rng.uniform(zlim[0], zlim[1], size=2000)
    val, err = _eval_c_quadtree(
        tree.root, tree.tab1, tree.c0, tree.cn, rlim, zlim, rq, zq
    )
    assert not np.any(err)

    exact = _bicubic_exact_derivs(rq, zq)
    np.testing.assert_allclose(val, exact, rtol=1e-8, atol=1e-9)


def _leaf_edge_midpoints(tree, rlim, zlim):
    """Return the midpoints of all interior leaf-cell edges and their normals.

    Every edge of every leaf cell is included, so the seams between levels are
    sampled at the resolution of both sides.
    """
    nx0, ny0 = tree.root.shape
    h = np.array([(rlim[1] - rlim[0]) / nx0, (zlim[1] - zlim[0]) / ny0])
    lo = np.array([rlim[0], zlim[0]])
    leaves = []
    for i0, j0 in np.ndindex(nx0, ny0):
        p1 = tree.root[i0, j0]
        if p1 < 0:
            leaves.append((lo + (i0, j0) * h, h))
            continue
        for k1 in range(DIM * DIM):
            c1 = lo + (np.array([i0, j0]) + np.array(divmod(k1, DIM)) / DIM) * h
            if tree.tab1[p1, k1] < 0:
                leaves.append((c1, h / DIM))
                continue
            for i2, j2 in np.ndindex(DIM, DIM):
                h2 = h / DIM**2
                leaves.append((c1 + (i2, j2) * h2, h2))

    points, normals = [], []
    for corner, size in leaves:
        for axis in range(2):
            for side in range(2):
                mid = corner + size / 2
                mid[axis] = corner[axis] + side * size[axis]
                if lo[axis] < mid[axis] < lo[axis] + h[axis] * (nx0, ny0)[axis]:
                    points.append(mid)
                    normals.append(np.eye(2)[axis])
    return np.array(points), np.array(normals)


def test_c2_continuity_across_all_seams():
    """Verify C0, C1, and C2 continuity across all leaf-cell edges, including
    L0|L1, L1|L2, hanging-node and concave seams.

    The quantities are evaluated at +-eps across each edge. For a C2 field the
    difference is the smooth change over 2*eps, so it shrinks in proportion to
    eps, whereas a discontinuity would not shrink at all. Comparing two values
    of eps thus detects jumps far below any fixed tolerance.
    """
    rlim = np.array([4.0, 8.0])
    zlim = np.array([-2.0, 2.0])
    nx0, ny0 = 8, 8

    # L-shaped L1 region plus nested L2 region to exercise concave corners
    l1_pts = np.array([[5.25, 0.25], [5.75, 0.25], [5.25, 0.75]])
    l2_pts = np.array([[5.5, 0.4]])

    tree = build_quadtree2d(
        target=_localized_target,
        rlim=rlim,
        zlim=zlim,
        nx0=nx0,
        ny0=ny0,
        l1_points=l1_pts,
        l2_points=l2_pts,
        end_condition="not-a-knot",
        grading=True,
    )
    assert np.any(tree.tab1 >= 0)
    points, normals = _leaf_edge_midpoints(tree, rlim, zlim)

    def jump(eps):
        r, z = (points + eps * normals).T
        above, err_a = _eval_c_quadtree(
            tree.root, tree.tab1, tree.c0, tree.cn, rlim, zlim, r, z
        )
        r, z = (points - eps * normals).T
        below, err_b = _eval_c_quadtree(
            tree.root, tree.tab1, tree.c0, tree.cn, rlim, zlim, r, z
        )
        assert not np.any(err_a) and not np.any(err_b)
        return np.abs(above - below), np.max(np.abs(above), axis=0)

    # (f, f_R, f_z, f_RR, f_zz, f_Rz) of each field at each point. Reducing
    # eps 100-fold reduces the difference 100-fold, except for rounding.
    jump_large, scale = jump(1e-7)
    jump_small, _ = jump(1e-9)
    assert np.all(jump_small <= 0.02 * jump_large + 1e-10 * scale)


def test_refinement_reduces_error():
    """L1 and L2 refinement around a localized feature reduces error."""
    rlim = np.array([4.0, 8.0])
    zlim = np.array([-2.0, 2.0])
    center = np.array([[5.5, 0.4]])

    t0 = build_quadtree2d(_localized_target, rlim, zlim, nx0=8, ny0=8)
    t1 = build_quadtree2d(
        _localized_target, rlim, zlim, nx0=8, ny0=8, l1_points=center
    )
    t2 = build_quadtree2d(
        _localized_target, rlim, zlim, nx0=8, ny0=8, l2_points=center
    )

    rng = np.random.default_rng(7)
    rq = 5.5 + rng.uniform(-0.005, 0.005, size=500)
    zq = 0.4 + rng.uniform(-0.005, 0.005, size=500)
    truth = _localized_target(rq, zq)

    e0 = np.max(np.abs(
        _eval_c_quadtree(t0.root, t0.tab1, t0.c0, t0.cn, rlim, zlim, rq, zq)[0][..., 0]
        - truth
    ))
    e1 = np.max(np.abs(
        _eval_c_quadtree(t1.root, t1.tab1, t1.c0, t1.cn, rlim, zlim, rq, zq)[0][..., 0]
        - truth
    ))
    e2 = np.max(np.abs(
        _eval_c_quadtree(t2.root, t2.tab1, t2.c0, t2.cn, rlim, zlim, rq, zq)[0][..., 0]
        - truth
    ))
    assert e1 < e0 * 0.05
    assert e2 < e1 * 0.05


def test_point_dilation_near_cell_boundary():
    """A point right on a coarse-cell edge dilates into both adjacent cells."""
    rlim = np.array([4.0, 8.0])
    zlim = np.array([-2.0, 2.0])
    edge_pt = np.array([[6.0, 0.0]])
    tree = build_quadtree2d(
        _bicubic_target, rlim, zlim, nx0=8, ny0=8, l1_points=edge_pt,
        grading=True,
    )
    assert tree.root[3, 3] >= 0 and tree.root[4, 3] >= 0
    assert tree.root[3, 4] >= 0 and tree.root[4, 4] >= 0


@pytest.mark.parametrize(
    "ascot",
    [
        pytest.param(True, id="with-file"),
        pytest.param(False, id="no-file"),
    ],
    indirect=True,
)
@pytest.mark.parametrize("with_dbrz", [False, True], ids=["2field", "4field"])
@pytest.mark.parametrize("refine_mode", ["none", "l1", "l2"])
def test_create_bfieldquadtree2d(ascot, helpers, with_dbrz, refine_mode):
    """Test create_bfieldquadtree2d staging, properties, export, HDF5, and C eval."""
    rgrid = np.linspace(4.0, 8.0, 33) * unyt.m
    zgrid = np.linspace(-2.0, 2.0, 33) * unyt.m
    rr, zz = np.meshgrid(rgrid.v, zgrid.v, indexing="ij")
    fields = _localized_target(rr, zz)
    psi = (fields[..., 0] + 10.0) * unyt.Wb / unyt.rad
    bphi = (fields[..., 1] / rr) * unyt.T

    kwargs = {
        "rgrid": rgrid,
        "zgrid": zgrid,
        "psi": psi,
        "bphi": bphi,
        "nx0": 6,
        "ny0": 6,
        "axisrz": np.array([6.2, 0.0]) * unyt.m,
        "psilimits": np.array([10.0, 12.0]) * unyt.Wb / unyt.rad,
    }
    if with_dbrz:
        kwargs["br"] = np.zeros_like(rr) * unyt.T
        kwargs["bz"] = np.zeros_like(rr) * unyt.T
    if refine_mode == "l1":
        kwargs["l1_points"] = np.array([[5.5, 0.4]]) * unyt.m
    elif refine_mode == "l2":
        kwargs["l2_points"] = np.array([[5.5, 0.4]]) * unyt.m

    data = GriddedBfieldToQuadtree(ascot, **kwargs, adaptive=False).data
    obj = ascot.data.create_bfieldquadtree2d(**data)
    out = obj.export()
    assert set(out.keys()) == {
        "rlim", "zlim", "axisrz", "psilimits", "root", "tab1", "c0", "cn",
    }

    expected_nfield = 4 if with_dbrz else 2
    assert obj.root.shape == (6, 6)
    assert obj.c0.shape == (7, 7, expected_nfield, 4)
    assert obj.cn.shape[1:] == (9, 9, expected_nfield, 4)
    np.testing.assert_allclose(obj.rlim.v, [4.0, 8.0])
    np.testing.assert_allclose(obj.zlim.v, [-2.0, 2.0])
    np.testing.assert_allclose(obj.axisrz.v, [6.2, 0.0])
    np.testing.assert_allclose(obj.psilimits.v, [10.0, 12.0])

    if refine_mode == "none":
        assert obj.tab1.shape == (0, 64)
        assert obj.cn.shape[0] == 0
    elif refine_mode == "l1":
        assert obj.tab1.shape[0] > 0
        assert np.all(obj.tab1 == -1)
    elif refine_mode == "l2":
        assert obj.tab1.shape[0] > 0
        assert np.any(obj.tab1 >= obj.tab1.shape[0])

    # Evaluate via libascot C Bfield_eval_* API (stage from HDF5 if saved)
    if obj._cdata is None:
        obj.stage()
    ax_r, ax_z = helpers.bfield_eval_axis_rz(obj, np.array([0.0]))
    assert ax_r[0] == obj.axisrz[0]
    assert ax_z[0] == obj.axisrz[1]

    ref_target = wrap_gridded_fields(
        rgrid.v, zgrid.v, [psi.v, rgrid.v[:, None] * bphi.v]
    )
    rq = np.array([5.5, 6.3, 7.0])
    zq = np.array([0.4, 0.2, -0.8])
    phi = np.zeros_like(rq)
    t = np.zeros_like(rq)

    psidpsi_c, _ = helpers.bfield_eval_psi_dpsi_and_rho_drho(
        obj, rq, phi, zq, t
    )
    b_c, _ = helpers.bfield_eval_b_db(obj, rq, phi, zq, t)
    ref = ref_target(rq, zq)

    # psi and Bphi = F / R
    np.testing.assert_allclose(psidpsi_c[0], ref[:, 0], rtol=0.06, atol=0.06)
    np.testing.assert_allclose(b_c[1], ref[:, 1] / rq, rtol=0.06, atol=0.06)
    if refine_mode == "l1":
        np.testing.assert_allclose(psidpsi_c[0, 0], ref[0, 0], rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(b_c[1, 0], ref[0, 1] / rq[0], rtol=2e-3, atol=2e-3)
    elif refine_mode == "l2":
        np.testing.assert_allclose(psidpsi_c[0, 0], ref[0, 0], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(b_c[1, 0], ref[0, 1] / rq[0], rtol=1e-5, atol=1e-5)

    # Read-only properties vs writeable export
    assert not obj.c0.flags.writeable
    assert out["c0"].flags.writeable

    # The exported data recreates the input
    copy = ascot.data.create_bfieldquadtree2d(**out, preview=True)
    for field in ["root", "tab1", "c0", "cn"]:
        np.testing.assert_array_equal(getattr(copy, field), out[field])


def test_validation_errors(ascot):
    """Invalid nx0/ny0 or out-of-bounds refinement points raise ValueError."""
    rgrid = np.linspace(4.0, 8.0, 10) * unyt.m
    zgrid = np.linspace(-2.0, 2.0, 10) * unyt.m
    psi = np.zeros((10, 10)) * unyt.Wb / unyt.rad
    bphi = np.ones((10, 10)) * unyt.T

    with pytest.raises(ValueError):
        GriddedBfieldToQuadtree(
            ascot, rgrid=rgrid, zgrid=zgrid, psi=psi, bphi=bphi, nx0=3, ny0=4,
            adaptive=False,
        )

    with pytest.raises(ValueError):
        GriddedBfieldToQuadtree(
            ascot, rgrid=rgrid, zgrid=zgrid, psi=psi, bphi=bphi, nx0=4, ny0=4,
            l1_points=np.array([[10.0, 0.0]]) * unyt.m, adaptive=False,
        )


def _bump_field(n: int, amplitude: float):
    """Gridded psi and bphi of a circular field with a local bump in psi."""
    rgrid = np.linspace(4.0, 8.0, n)
    zgrid = np.linspace(-2.0, 2.0, n)
    rr, zz = np.meshgrid(rgrid, zgrid, indexing="ij")
    psi = 0.5 * ((rr - 6.0)**2 + zz**2) + amplitude * np.exp(
        -((rr - 6.2)**2 + (zz - 0.3)**2) / 0.01
    )
    return {
        "rgrid": rgrid * unyt.m,
        "zgrid": zgrid * unyt.m,
        "psi": psi * unyt.Wb / unyt.rad,
        "bphi": 30.0 / rr * unyt.T,
        "axisrz": np.array([6.0, 0.0]) * unyt.m,
        "psilimits": np.array([0.0, 2.0]) * unyt.Wb / unyt.rad,
    }


def test_adaptive_smooth_field_is_not_refined(ascot):
    """A field the coarse grid represents exactly gets no patches."""
    template = GriddedBfieldToQuadtree(
        ascot, **_bump_field(41, 0.0), nx0=8, ny0=8
    )
    assert template.report["n1"] == 0
    assert template.report["unmet"] == []
    assert np.all(template.data["root"] == -1)


def test_adaptive_refines_local_feature(ascot):
    """A local feature is refined locally until the tolerances are met."""
    tolerances = {"psi": 1e-4, "b": 1e-3, "jac": 1e-2}
    field = _bump_field(121, 0.01)
    template = GriddedBfieldToQuadtree(
        ascot, **field, nx0=12, ny0=12, tolerances=tolerances
    )
    report = template.report
    assert report["unmet"] == []
    assert report["n2"] > 0
    refined = np.argwhere(template.data["root"] >= 0)
    assert 0 < refined.shape[0] < 12 * 12 / 2
    for level_error in report["max_error"].values():
        for quantity, error in level_error.items():
            assert error <= tolerances[quantity]

    # Check the created input against the input data at random points
    leaf = template.create_input(preview=True)
    rng = np.random.default_rng(0)
    r = rng.uniform(4.0, 8.0, 2000)
    z = rng.uniform(-2.0, 2.0, 2000)
    target = wrap_gridded_fields(
        field["rgrid"].v, field["zgrid"].v,
        [field["psi"].v, field["rgrid"].v[:, None] * field["bphi"].v],
    )
    ref = field_quantities(target, r, z)
    bphi, brdr = evaluate(
        r * unyt.m, 0 * unyt.rad, z * unyt.m, 0 * unyt.s, "bphi", "brdr",
        bfield=leaf,
    )
    bnorm = np.linalg.norm(ref["b"], axis=-1)
    assert np.all(np.abs(bphi.v - ref["b"][:, 1]) / bnorm < tolerances["b"])
    assert np.all(
        np.abs(brdr.v - ref["jac"][:, 0]) / bnorm < 2 * tolerances["jac"]
    )


def test_input_accuracy_estimate():
    """The estimated accuracy of gridded data matches the true error."""
    k = 1.5

    def target(r, z, dr=0, dz=0):
        psi = k**(dr + dz) * np.sin(k * r + dr * np.pi / 2) * np.cos(
            k * z + dz * np.pi / 2
        )
        f = np.full_like(r, 30.0 if dr == dz == 0 else 0.0)
        return np.stack([psi, f], axis=-1)

    rgrid = np.linspace(4.0, 8.0, 41)
    zgrid = np.linspace(-2.0, 2.0, 41)
    rr, zz = np.meshgrid(rgrid, zgrid, indexing="ij")
    fields = list(np.moveaxis(target(rr, zz), -1, 0))
    estimate = estimate_input_accuracy(rgrid, zgrid, fields, 4, 4, 2.0)

    r, z = np.random.default_rng(0).uniform(
        [4.0, -2.0], [8.0, 2.0], (20000, 2)
    ).T
    est = field_quantities(wrap_gridded_fields(rgrid, zgrid, fields), r, z)
    ref = field_quantities(target, r, z)
    bnorm = np.linalg.norm(ref["b"], axis=-1)
    true = np.array([
        np.max(np.abs(est["psi"] - ref["psi"])) / 2.0,
        np.max(np.linalg.norm(est["b"] - ref["b"], axis=-1) / bnorm),
        np.max(np.linalg.norm(est["jac"] - ref["jac"], axis=-1) / bnorm),
    ])
    ratio = estimate.max(axis=(0, 1)) / true
    assert np.all((ratio > 0.7) & (ratio < 1.5))


def test_adaptive_tolerance_limited_by_input(ascot):
    """With coarse input the tolerances are raised to the input accuracy."""
    template = GriddedBfieldToQuadtree(
        ascot, **_bump_field(25, 0.01), nx0=8, ny0=8
    )
    report = template.report
    assert report["limited_by_input"] > 0
    assert report["unmet"] == []
