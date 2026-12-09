/**
 * Adaptive 2D compact-spline tree (see "interp.h").
 */
#include "defines.h"
#include "interp.h"
#include <stdlib.h>
#include <string.h>

/** Return a malloc'd copy of src, or NULL if size is zero. */
static void *copy(const void *src, size_t size, int *err)
{
    if (size == 0)
        return NULL;
    void *dst = malloc(size);
    if (dst == NULL)
        *err = 1;
    else
        memcpy(dst, src, size);
    return dst;
}

int Quadtree2D_init(
    Quadtree2D *tree, int32_t nx0, int32_t ny0, int32_t nfield, int32_t n1,
    int32_t n2, double xlim[2], double ylim[2], int32_t *root, int32_t *tab1,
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

    size_t point = (size_t)nfield * NSIZE_COMP2D * sizeof(double);
    int err = 0;
    tree->root = copy(root, (size_t)nx0 * ny0 * sizeof(int32_t), &err);
    tree->tab1 = copy(tab1, (size_t)n1 * 64 * sizeof(int32_t), &err);
    tree->c0 = copy(c0, (size_t)(nx0 + 1) * (ny0 + 1) * point, &err);
    tree->cn = copy(cn, (size_t)(n1 + n2) * 9 * 9 * point, &err);
    if (err)
        Quadtree2D_free(tree);
    return err;
}

void Quadtree2D_free(Quadtree2D *tree)
{
    free(tree->root);
    free(tree->tab1);
    free(tree->c0);
    free(tree->cn);
}
