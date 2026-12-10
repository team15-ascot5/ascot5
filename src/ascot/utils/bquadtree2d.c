/**
 * Adaptive 2D compact-spline tree (see "interp.h").
 */
#include "defines.h"
#include "interp.h"

void BQuadtree2D_init(
    BQuadtree2D *tree, size_t nx0, size_t ny0, size_t nfield, size_t n1,
    size_t n2, double xlim[2], double ylim[2], int *root, int *tab1,
    double *c0, double *cn)
{
    tree->nx0 = nx0;
    tree->ny0 = ny0;
    tree->nfield = nfield;
    tree->n1 = n1;
    tree->n2 = n2;
    tree->xlim[0] = xlim[0];
    tree->xlim[1] = xlim[1];
    tree->ylim[0] = ylim[0];
    tree->ylim[1] = ylim[1];
    tree->root = root;
    tree->tab1 = tab1;
    tree->c0 = c0;
    tree->cn = cn;
}
