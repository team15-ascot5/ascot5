/**
 * @file bfield_quadtree2d.h
 * Axisymmetric tokamak magnetic field stored in an adaptive spline tree.
 *
 * The tree stores psi - psi_axis and F = R*Bphi, optionally followed by
 * residual B_R and B_z.
 */
#ifndef BFIELD_QUADTREE2D_H
#define BFIELD_QUADTREE2D_H
#include "bfield.h"
#include "defines.h"
#include "parallel.h"

/**
 * Initialize the adaptive spline-tree tokamak magnetic field data.
 *
 * Assigns the fields in the struct. The tree data is not copied.
 *
 * @param bfield The struct to initialize.
 * @param nx0 Coarse cells in R.
 * @param ny0 Coarse cells in z.
 * @param nfield Fields stored at each point.
 * @param n1 Number of level-1 patches.
 * @param n2 Number of level-2 patches.
 * @param rlim Box limits in R [m].
 * @param zlim Box limits in z [m].
 * @param axisrz Magnetic axis (R, z) coordinates [m].
 * @param psilimits Poloidal flux at axis and separatrix [Wb/rad].
 * @param root Level-1 patch of each coarse cell, or -1 [nx0][ny0].
 * @param tab1 Level-2 patch of each level-1 cell, or -1 [n1][64].
 * @param c0 Coarse grid data [nx0+1][ny0+1][nfield][4].
 * @param cn Patch data [n1+n2][9][9][nfield][4].
 *
 * @return Zero if the initialization succeeded.
 */
int BfieldQuadtree2D_init(
    BfieldQuadtree2D *bfield, size_t nx0, size_t ny0, size_t nfield,
    size_t n1, size_t n2, double rlim[2], double zlim[2], real axisrz[2],
    real psilimits[2], int *root, int *tab1, double *c0, double *cn);

/**
 * Free allocated resources.
 *
 * This is a no-op since the tree data is owned by the caller of
 * BfieldQuadtree2D_init.
 *
 * @param bfield The struct whose fields are deallocated.
 */
void BfieldQuadtree2D_free(BfieldQuadtree2D *bfield);

/**
 * Offload data to the accelerator.
 *
 * @param bfield The struct to offload.
 */
void BfieldQuadtree2D_offload(BfieldQuadtree2D *bfield);
#endif
