"""Defines :class:`BfieldQuadtree2D` axisymmetric adaptive spline-tree field
input class and the corresponding factory method.
"""
import ctypes
from typing import Optional

import unyt
import numpy as np
from numpy.ctypeslib import ndpointer

from a5py import utils
from a5py.libascot import LIBASCOT, DataStruct, BQuadtree2D, init_fun
from a5py.exceptions import AscotMeltdownError
from a5py.data.access import InputVariant, Leaf, TreeMixin
from a5py.physlib.quadtree2d import (
    EndCondition,
    build_quadtree2d,
    wrap_gridded_fields,
)


# pylint: disable=too-few-public-methods
class Struct(DataStruct):
    """Python wrapper for the BfieldQuadtree2D struct in bfield_data.h."""

    _fields_ = [
        ("axisrz", ctypes.c_double * 2),
        ("psilimits", ctypes.c_double * 2),
        ("tree", BQuadtree2D),
        ]


init_fun(
    "BfieldQuadtree2D_init",
    ctypes.POINTER(Struct),
    *(5*[ctypes.c_size_t]),
    *(4*[ndpointer(ctypes.c_double)]),
    *(2*[ndpointer(ctypes.c_int)]),
    *(2*[ndpointer(ctypes.c_double)]),
    restype=ctypes.c_int32,
    )

init_fun("BfieldQuadtree2D_free", ctypes.POINTER(Struct))


@Leaf.register
class BfieldQuadtree2D(InputVariant):
    """Axisymmetric tokamak field stored in an adaptive spline tree."""

    _cdata: Optional[Struct]

    @property
    def rlim(self) -> unyt.unyt_array:
        """Box limits in :math:`R`."""
        if self._cdata is not None:
            return self._cdata.tree.readonly_carray("xlim", (2,), "m")
        assert self._file is not None
        return self._file.read("rlim")

    @property
    def zlim(self) -> unyt.unyt_array:
        """Box limits in :math:`z`."""
        if self._cdata is not None:
            return self._cdata.tree.readonly_carray("ylim", (2,), "m")
        assert self._file is not None
        return self._file.read("zlim")

    @property
    def axisrz(self) -> unyt.unyt_array:
        r"""Magnetic axis :math:`(R, z)` coordinates."""
        if self._cdata is not None:
            return self._cdata.readonly_carray("axisrz", (2,), "m")
        assert self._file is not None
        return self._file.read("axisrz")

    @property
    def psilimits(self) -> unyt.unyt_array:
        """Poloidal flux values on the magnetic axis and on the separatrix."""
        if self._cdata is not None:
            return self._cdata.readonly_carray("psilimits", (2,), "Wb/rad")
        assert self._file is not None
        return self._file.read("psilimits")

    @property
    def root(self) -> np.ndarray:
        """Level-1 patch index of each coarse cell, or -1 (nx0, ny0)."""
        if self._cdata is not None:
            tree = self._cdata.tree
            return tree.readonly_carray("root", (tree.nx0, tree.ny0))
        assert self._file is not None
        return self._file.read("root")

    @property
    def tab1(self) -> np.ndarray:
        """Level-2 patch index of each level-1 cell, or -1 (n1, 64)."""
        if self._cdata is not None:
            tree = self._cdata.tree
            return tree.readonly_carray("tab1", (tree.n1, 64))
        assert self._file is not None
        return self._file.read("tab1")

    @property
    def c0(self) -> np.ndarray:
        """Coarse grid point data (nx0+1, ny0+1, nfield, 4)."""
        if self._cdata is not None:
            tree = self._cdata.tree
            return tree.readonly_carray(
                "c0", (tree.nx0 + 1, tree.ny0 + 1, tree.nfield, 4)
                )
        assert self._file is not None
        return self._file.read("c0")

    @property
    def cn(self) -> np.ndarray:
        """Patch point data (n1+n2, 9, 9, nfield, 4)."""
        if self._cdata is not None:
            tree = self._cdata.tree
            return tree.readonly_carray(
                "cn", (tree.n1 + tree.n2, 9, 9, tree.nfield, 4)
                )
        assert self._file is not None
        return self._file.read("cn")

    #pylint: disable=too-many-arguments
    def _stage(
            self, rlim: unyt.unyt_array,
            zlim: unyt.unyt_array,
            axisrz: unyt.unyt_array,
            psilimits: unyt.unyt_array,
            root: np.ndarray,
            tab1: np.ndarray,
            c0: np.ndarray,
            cn: np.ndarray,
            ) -> None:
        # The tree uses the data in place, so it is copied here to make sure it
        # is C-contiguous and not shared with the caller. The struct keeps the
        # copies alive; they are released with the struct.
        buffers = {
            name: np.array(data, dtype=dtype, order="C", copy=True)
            for name, data, dtype in [
                ("root", root, np.intc), ("tab1", tab1, np.intc),
                ("c0", c0, np.float64), ("cn", cn, np.float64),
                ]
            }
        for buffer in buffers.values():
            buffer.flags.writeable = False
        n1 = buffers["tab1"].shape[0]
        self._cdata = Struct()
        self._cdata._buffers = buffers
        if LIBASCOT.BfieldQuadtree2D_init(
            ctypes.byref(self._cdata), root.shape[0], root.shape[1],
            c0.shape[2], n1, cn.shape[0] - n1, rlim.v, zlim.v, axisrz.v,
            psilimits.v, buffers["root"], buffers["tab1"], buffers["c0"],
            buffers["cn"],
            ):
            self._cdata = None
            raise AscotMeltdownError("Could not initialize struct.")

    def _save_data(self) -> None:
        assert self._file is not None
        for field in [
            "rlim", "zlim", "axisrz", "psilimits", "root", "tab1", "c0", "cn",
        ]:
            self._file.write(field, getattr(self, field))

    def export(self) -> dict[str, unyt.unyt_array | np.ndarray]:
        fields = [
            "rlim", "zlim", "axisrz", "psilimits", "root", "tab1", "c0", "cn",
        ]
        return {field: getattr(self, field).copy() for field in fields}

    def stage(self) -> None:
        super().stage()
        self._stage(
            rlim=self.rlim, zlim=self.zlim, axisrz=self.axisrz,
            psilimits=self.psilimits, root=self.root, tab1=self.tab1,
            c0=self.c0, cn=self.cn,
            )

    def unstage(self) -> None:
        super().unstage()
        assert self._cdata is not None
        LIBASCOT.BfieldQuadtree2D_free(ctypes.byref(self._cdata))
        self._cdata = None


# pylint: disable=too-few-public-methods
class CreateMixin(TreeMixin):
    """Provides the factory method."""

    #pylint: disable=protected-access, too-many-arguments, too-many-locals
    def create_bfieldquadtree2d(
            self,
            rgrid: utils.ArrayLike,
            zgrid: utils.ArrayLike,
            psi: utils.ArrayLike,
            bphi: utils.ArrayLike,
            nx0: int,
            ny0: int,
            l1_points: Optional[utils.ArrayLike]=None,
            l2_points: Optional[utils.ArrayLike]=None,
            br: Optional[utils.ArrayLike]=None,
            bz: Optional[utils.ArrayLike]=None,
            axisrz: Optional[utils.ArrayLike]=None,
            psilimits: Optional[utils.ArrayLike]=None,
            end_condition: EndCondition="not-a-knot",
            note: Optional[str]=None,
            activate: bool=False,
            preview: bool=False,
            save: Optional[bool]=None,
            ) -> BfieldQuadtree2D:
        r"""Create an axisymmetric field stored in an adaptive spline tree.

        Builds a C2-continuous hierarchical cubic B-spline quadtree from
        tabulated 2D field data and stores the resulting compact-spline corner
        values ``(f, f_RR, f_zz, f_RRzz)`` for ``psi - psilimits[0]``,
        ``F = R * bphi``, and optionally residual ``br``, ``bz``.

        Parameters
        ----------
        rgrid : array_like (nr,)
            Uniform grid in :math:`R` on which the input fields are tabulated.
        zgrid : array_like (nz,)
            Uniform grid in :math:`z` on which the input fields are tabulated.
        psi : array_like (nr, nz)
            Tabulated values of poloidal flux.
        bphi : array_like (nr, nz)
            Tabulated values of toroidal magnetic field.
        nx0 : int
            Number of coarse (level-0) cells in :math:`R` (must be >= 4).
        ny0 : int
            Number of coarse (level-0) cells in :math:`z` (must be >= 4).
        l1_points : array_like (N, 2), *optional*
            List of :math:`(R, z)` coordinates where level-1 refinement
            (:math:`h_0 / 8`) is requested.
        l2_points : array_like (M, 2), *optional*
            List of :math:`(R, z)` coordinates where level-2 refinement
            (:math:`h_0 / 64`) is requested. Level-1 patches are automatically
            grown around level-2 patches to preserve nesting and accuracy.
        br : array_like (nr, nz), *optional*
            Tabulated values of residual :math:`B_R` component.
        bz : array_like (nr, nz), *optional*
            Tabulated values of residual :math:`B_z` component.
        axisrz : array_like (2,), *optional*
            Magnetic axis :math:`(R, z)` coordinates.
        psilimits : array_like (2,), *optional*
            Poloidal flux values on the magnetic axis and on the separatrix.
        end_condition : {"not-a-knot", "natural"}, *optional*
            Boundary condition for the level-0 cubic spline. Default is
            ``"not-a-knot"``.
        note : str, *optional*
            A short note to document this data.
        activate : bool, *optional*
            Set this input as active on creation.
        preview : bool, *optional*
            If ``True``, the input is created but it is not included in the data
            structure nor saved to disk.
        save : bool, *optional*
            Store this input to disk.

        Returns
        -------
        data : :class:`.BfieldQuadtree2D`
            Input variant created from the given parameters.
        """
        with utils.validate_variables() as v:
            rgrid = v.validate("rgrid", rgrid, (-1,), "m")
            zgrid = v.validate("zgrid", zgrid, (-1,), "m")
            nx0_arr = v.validate("nx0", nx0, (), dtype="i8")
            ny0_arr = v.validate("ny0", ny0, (), dtype="i8")

        nr, nz = rgrid.size, zgrid.size
        with_dbrz = br is not None or bz is not None
        with utils.validate_variables() as v:
            psi = v.validate("psi", psi, (nr, nz), "Wb/rad")
            bphi = v.validate("bphi", bphi, (nr, nz), "T")
            if with_dbrz:
                br = v.validate(
                    "br", br, (nr, nz), "T", default=np.zeros((nr, nz))
                    )
                bz = v.validate(
                    "bz", bz, (nr, nz), "T", default=np.zeros((nr, nz))
                    )
            axisrz = v.validate(
                "axisrz", axisrz, (2,), "m", default=np.array([6.2, 0.0])
                )
            psilimits = v.validate(
                "psilimits", psilimits, (2,), "Wb/rad",
                default=np.array([0.0, 0.0]),
                )
            l1_pts: Optional[unyt.unyt_array] = None
            if l1_points is not None:
                l1_pts = v.validate("l1_points", l1_points, (-1, 2), "m")
            l2_pts: Optional[unyt.unyt_array] = None
            if l2_points is not None:
                l2_pts = v.validate("l2_points", l2_points, (-1, 2), "m")

        utils.validate_abscissa(rgrid, "rgrid")
        utils.validate_abscissa(zgrid, "zgrid")

        rlim = rgrid[[0, -1]]
        zlim = zgrid[[0, -1]]
        psi_shifted = psi.v - psilimits.v[0]
        f_tor = rgrid.v[:, None] * bphi.v
        fields = [psi_shifted, f_tor]
        if with_dbrz:
            assert br is not None and bz is not None
            fields.extend([br.v, bz.v])

        target = wrap_gridded_fields(rgrid.v, zgrid.v, fields)
        tree = build_quadtree2d(
            target=target,
            rlim=rlim.v,
            zlim=zlim.v,
            nx0=int(nx0_arr.item()),
            ny0=int(ny0_arr.item()),
            l1_points=None if l1_pts is None else l1_pts.v,
            l2_points=None if l2_pts is None else l2_pts.v,
            end_condition=end_condition,
            grading=True,
            )

        leaf = BfieldQuadtree2D(note=note)
        leaf._stage(
            rlim=rlim, zlim=zlim, axisrz=axisrz, psilimits=psilimits,
            root=tree.root, tab1=tree.tab1, c0=tree.c0, cn=tree.cn,
            )
        if preview:
            return leaf
        self._treemanager.enter_leaf(
            leaf, activate=activate, save=save, category="bfield",
            )
        return leaf
