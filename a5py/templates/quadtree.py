import numpy as np
import unyt

from a5py import Ascot, utils
from a5py.engine.interpolate import evaluate
from a5py.physlib import quadtree2d

from .template import InputTemplate


class GriddedBfieldToQuadtree(InputTemplate):

    # pylint: disable=too-many-arguments, too-many-locals
    def __init__(
        self,
        ascot: Ascot,
        rgrid,
        zgrid,
        psi,
        bphi,
        nx0: int,
        ny0: int,
        br=None,
        bz=None,
        axisrz=None,
        psilimits=None,
        l1_points=None,
        l2_points=None,
        tolerances=None,
        adaptive: bool = True,
        max_zoom: int = quadtree2d.MAX_ZOOM,
        end_condition: quadtree2d.EndCondition = "not-a-knot",
    ):
        """Store a gridded axisymmetric field in an adaptive spline tree.

        The box of the tree is the extent of the grid, and it is divided into
        ``nx0`` x ``ny0`` coarse cells. Each coarse cell can be refined to
        8 x 8 level-1 cells, and those in turn to 8 x 8 level-2 cells. The grid
        does not need to align with the cells of the tree.

        With ``adaptive=True`` the cells are refined until the error of the
        tree in every cell is below the tolerances. The tree cannot be more
        accurate than the input itself, so in each coarse cell the tolerance is
        raised to twice the estimated accuracy of the input. The outcome is
        summarized in :attr:`report` (see
        :func:`a5py.physlib.quadtree2d.build_quadtree2d_adaptive`).

        Cells within 3 level-1 cells of the box edge cannot be fully refined.
        If the report lists cells there, increase ``nx0`` and ``ny0`` or
        enlarge the box.

        Parameters
        ----------
        ascot : :class:`Ascot`
            The Ascot object where the input will be created.
        rgrid : array_like (nr,)
            Uniform grid in :math:`R` on which the fields are tabulated.
        zgrid : array_like (nz,)
            Uniform grid in :math:`z` on which the fields are tabulated.
        psi : array_like (nr, nz)
            Poloidal flux.
        bphi : array_like (nr, nz)
            Toroidal magnetic field.
        nx0 : int
            Number of coarse cells in :math:`R` (at least 4).
        ny0 : int
            Number of coarse cells in :math:`z` (at least 4).
        br : array_like (nr, nz), *optional*
            Residual :math:`B_R` not described by psi.
        bz : array_like (nr, nz), *optional*
            Residual :math:`B_z` not described by psi.
        axisrz : array_like (2,), *optional*
            Magnetic axis :math:`(R, z)` coordinates.
        psilimits : array_like (2,), *optional*
            Poloidal flux values on the magnetic axis and on the separatrix.
        l1_points : array_like (N, 2), *optional*
            :math:`(R, z)` points refined to level 1 regardless of the error.
        l2_points : array_like (M, 2), *optional*
            :math:`(R, z)` points refined to level 2 regardless of the error.
        tolerances : dict, *optional*
            Maximum errors ``"psi"``, ``"b"`` and ``"jac"``; see
            :data:`a5py.physlib.quadtree2d.TOLERANCES` for the defaults and
            normalizations.
        adaptive : bool, *optional*
            Refine the tree automatically. If ``False``, only the given points
            are refined.
        max_zoom : int, *optional*
            Finest level the adaptive refinement may use (0, 1 or 2).
        end_condition : {"not-a-knot", "natural"}, *optional*
            End condition for the coarse cubic spline.
        """
        with utils.validate_variables() as v:
            rgrid = v.validate("rgrid", rgrid, (-1,), "m")
            zgrid = v.validate("zgrid", zgrid, (-1,), "m")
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
            if l1_points is not None:
                l1_points = v.validate("l1_points", l1_points, (-1, 2), "m").v
            if l2_points is not None:
                l2_points = v.validate("l2_points", l2_points, (-1, 2), "m").v
        utils.validate_abscissa(rgrid, "rgrid")
        utils.validate_abscissa(zgrid, "zgrid")

        rlim, zlim = rgrid[[0, -1]], zgrid[[0, -1]]
        fields = [psi.v - psilimits.v[0], rgrid.v[:, None] * bphi.v]
        if with_dbrz:
            fields.extend([br.v, bz.v])
        target = quadtree2d.wrap_gridded_fields(rgrid.v, zgrid.v, fields)

        self.report = None
        if adaptive:
            psinorm = np.abs(np.diff(psilimits.v))[0] or np.ptp(fields[0])

            def evaluate_tree(tree, r, z):
                leaf = ascot.data.create_bfieldquadtree2d(
                    rlim, zlim, axisrz, psilimits, *tree, preview=True,
                    )
                q = evaluate(
                    r * unyt.m, 0 * unyt.rad, z * unyt.m, 0 * unyt.s, "psi",
                    "br", "bphi", "bz", "brdr", "brdz", "bphidr", "bphidz",
                    "bzdr", "bzdz", bfield=leaf,
                    )
                q = [x.v for x in q]
                return {
                    "psi": q[0] - psilimits.v[0],
                    "b": np.stack(q[1:4], axis=-1),
                    "jac": np.stack(q[4:], axis=-1),
                }

            tree, self.report = quadtree2d.build_quadtree2d_adaptive(
                target, rlim.v, zlim.v, nx0, ny0, evaluate_tree, psinorm,
                accuracy=quadtree2d.estimate_input_accuracy(
                    rgrid.v, zgrid.v, fields, nx0, ny0, psinorm,
                    ),
                tolerances=tolerances, l1_points=l1_points,
                l2_points=l2_points, max_zoom=max_zoom,
                input_step=(rgrid.v[1] - rgrid.v[0], zgrid.v[1] - zgrid.v[0]),
                end_condition=end_condition,
                )
        else:
            tree = quadtree2d.build_quadtree2d(
                target, rlim.v, zlim.v, nx0, ny0, l1_points, l2_points,
                end_condition=end_condition,
                )

        data = {
            "rlim": rlim,
            "zlim": zlim,
            "axisrz": axisrz,
            "psilimits": psilimits,
            **tree._asdict(),
        }
        super().__init__(ascot, "bfieldquadtree2d", data)
