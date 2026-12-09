/**
 * Implements "bfield_quadtree2d.h".
 */
#include "bfield_quadtree2d.h"
#include "bfield.h"
#include "defines.h"
#include "utils/interp.h"

int BfieldQuadtree2D_init(
    BfieldQuadtree2D *bfield, int32_t nx0, int32_t ny0, int32_t nfield,
    int32_t n1, int32_t n2, double rlim[2], double zlim[2], real axisrz[2],
    real psilimits[2], int32_t *root, int32_t *tab1, double *c0, double *cn)
{
    bfield->axisrz[0] = axisrz[0];
    bfield->axisrz[1] = axisrz[1];
    bfield->psilimits[0] = psilimits[0];
    bfield->psilimits[1] = psilimits[1];
    return Quadtree2D_init(
        &bfield->tree, nx0, ny0, nfield, n1, n2, rlim, zlim, root, tab1, c0,
        cn);
}

void BfieldQuadtree2D_free(BfieldQuadtree2D *bfield)
{
    Quadtree2D_free(&bfield->tree);
}

void BfieldQuadtree2D_offload(BfieldQuadtree2D *bfield)
{
    (void)bfield;
    GPU_MAP_TO_DEVICE(
        bfield->tree,
        bfield->tree.root [0:bfield->tree.nx0 * bfield->tree.ny0],
        bfield->tree.tab1 [0:bfield->tree.n1 * 64],
        bfield->tree.c0 [0:(bfield->tree.nx0 + 1) * (bfield->tree.ny0 + 1) *
                         bfield->tree.nfield * NSIZE_COMP2D],
        bfield->tree.cn [0:(bfield->tree.n1 + bfield->tree.n2) * 9 * 9 *
                         bfield->tree.nfield * NSIZE_COMP2D])
}
