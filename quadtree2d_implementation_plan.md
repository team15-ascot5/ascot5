# Implementation Plan: Adaptive 2D Compact-Spline Magnetic Field (`BfieldQuadtree2D`)

A NanoVDB-style, fixed-depth, position-independent tree of compact bicubic
splines for axisymmetric magnetic fields. It lives next to the existing uniform
`BfieldSpline2D` and does not replace it.

## 0. Decisions

| Decision | Meaning in this plan |
|---|---|
| Query-time data uses ASCOT's **compact splines** | Every cell is evaluated from `(f, f_RR, f_zz, f_RRzz)` at its 4 corners with the math in `interp2Dcomp.c`. No aprons and no neighbour lookups. |
| **8×8 zoom factor** | A refined cell is replaced by a node of 8×8 child cells (h → h/8). `LOG2DIM = 3` is a macro; the Python builder can also run with ratio 4 for testing. |
| **At most 2 zooms** | Fixed depth: level 0 (h₀), level 1 (h₀/8), level 2 (h₀/64). |
| **Base grid chosen freely** | Level 0 is a plain `nx0 × ny0` grid with shared corners over any box, exactly like `Spline2D` (e.g. 100×200). |
| **Manual accuracy control** | Base resolution, maximum zoom, manual refinement regions, optional automatic refinement to tolerances (§3.6). |
| **Stored and evaluated in `double`** | The tree's data is `double`, and its evaluation runs in `double` even in a single-precision build. Only the returned values are cast to `real`. Rounding stays ≤ ~1e-8 relative for realistic fields (§2.6), so there are no precision workarounds in the format. Float storage was evaluated and deferred (§9). |

**Relation to NanoVDB.** We borrow:
- an integer index space with a precomputed affine map from world coordinates;
- fixed-depth nodes, each with a dense child table (as NanoVDB's `InternalData::mTable`);
- a single contiguous, position-independent buffer.

The analogy is structural only:
- NanoVDB has a hashed root, 32³ and 16³ internal nodes, and 8³ leaves.
- Its tiles are constants, whereas every one of our levels carries interpolation data.
- Our root is a dense grid, because a 2D tokamak box has no sparsity to exploit.
- We do not include `ReadAccessor` (§6.4).

---

## 1. Overview

```text
 world (R,z) ──affine──▶ finest index  I = floor((R-Rmin)/h₂),  J = floor((z-zmin)/h₂),  h₂ = h₀/64
   level-0 cell   (i0, j0) = (I>>6, J>>6)        root[i0][j0] = -1 → evaluate on the level-0 grid
                                                               = n1 → level-1 node n1
   level-1 cell   k1 = ((I>>3)&7)·8 + ((J>>3)&7) tab1[n1][k1]  = -1 → evaluate in node n1
                                                               = n2 → level-2 node n2
   level-2 cell   (I&7, J&7)                                          evaluate in node n2
```

- **Level 0** is a uniform compact-spline grid of (nx0+1)×(ny0+1) corner points, identical in layout to `Spline2D` except that fields are interleaved.
- **Levels 1 and 2** are nodes of 9×9 corner points (8×8 cells).
- The user gives `rlim`, `zlim`, `nx0`, `ny0` (any integers ≥ 4), so h₀R = (rmax − rmin)/nx0 and h₀z = (zmax − zmin)/ny0. Cells need not be square.

**Fields stored on the shared topology:**
- `psi`, stored as ψ − ψ_axis (ψ_axis = `psilimits[0]`) and added back on output. This removes the large constant offset that would otherwise dominate rounding (§2.6). Derivatives are unaffected.
- `F = R·B_φ` (T·m). Storing F is an exact change of variable, B_φ = F/R. F is constant in vacuum and a flux function in the plasma, so it is much smoother than B_φ. Derivatives: ∂_R B_φ = F_R/R − F/R², ∂_z B_φ = F_z/R.
- Optionally a residual pair `δB_R, δB_z`, for parity with `BfieldSpline2D`, which carries `br` and `bz`.

---

## 2. Mathematical construction

### 2.1 Representation

The field is a **hierarchical cubic B-spline** (HB-spline: Forsey & Bartels 1988; Kraft 1997):

  S = Σ_k w⁰_k B⁰_k + Σ_{k∈A₁} Δw¹_k B¹_k + Σ_{k∈A₂} Δw²_k B²_k

- B^L_k is the tensor-product uniform cubic B-spline on the level-L knot grid, with spacing h_L = h₀/8^L.
- The grids are nested.
- Ω_L is the closed union of level-L cells, with Ω₂ ⊂ Ω₁ ⊂ D, where D is the box.

**Activity rule.** A correction B^L_k (L ≥ 1) is active, k ∈ A_L, iff its support lies inside Ω_L:
- In index form: centre (k,l) is active iff all 4×4 level-L cells `[k−2..k+1]×[l−2..l+1]` belong to Ω_L.
- This is an erosion of the cell mask, and it handles concave corners and L-shapes correctly.
- The box edge is treated like a seam: corrections vanish there to C².

### 2.2 Invariants (verified by two independent reviews)

- **(I1) S is C² on D.** Every term is C² on ℝ².
- **(I2) S is a single bicubic polynomial on every leaf cell of level L.**
  - Terms of level ≤ L are polynomial there, because their knots are a subset of the level-L knots.
  - Terms of level > L have support in Ω_{L+1}, so they vanish on the cell.
- **(I3) The 16 compact values (f, f_RR, f_zz, f_RRzz) at a leaf cell's corners reproduce S exactly on that cell.** In 1D, {1−t, t, (1−t)³−(1−t), t³−t} spans the cubics; take the tensor product.

Neighbouring cells of any levels, including hanging nodes, sample the same C² function. They therefore agree in value and first and second derivatives on shared edges, up to rounding. The third derivative jumps at seams, as it does at every knot of `Spline2D`.

### 2.3 Grading rules (accuracy, not continuity)

The invariants hold for any nesting. **Accuracy** needs two grading rules, both measured independently in 1D:

1. **Seam ramp.** A level-(L+1) correction ramps from zero at ∂Ω_{L+1} to full size within about 2 fine cells. At ratio 8 this amplifies the second-derivative (∇B) error in the first refined cells by about 2.3×, against 1.0× at ratio 2. Values are not amplified.
   - Remedy: dilate refined sets (§3.2), so the ramp falls in cells whose coarse error is well under the tolerance.
2. **Nesting margin.** Level-L corrections are inactive in the 2-cell ring inside ∂Ω_L, so the residual there is still coarse-sized. If Ω_{L+1} reaches into that ring, its steep ramp fits a coarse residual. ∇B then gets up to about 25× worse than with no refinement.
   - Rule: **Ω_{L+1} ⊂ erode(Ω_L, 3 level-L cells)**, where ∂Ω_L includes the box edge.
   - Remedy for errors near ∂Ω_L: **grow Ω_L outward**, which measured 70–1400× better, rather than refining deeper.

The ROI (§3.5) must lie at least one level-0 cell inside the box, because level-1 corrections are locked at the box edge too.

### 2.4 Level-0 fit and end conditions

- Interpolate the target at the level-0 nodes using nx0+3 weights per axis.
- **Default: not-a-knot**, meaning f‴ is continuous at the first and last interior knot: w₋₁ − 4w₀ + 6w₁ − 4w₂ + w₃ = 0, mirrored at the other end. Separable, banded solve.
- **Option: `natural`** (w₋₁ = 2w₀ − w₁):
  - It forces ψ_RR = 0 (resp. ψ_zz = 0) on the box edges, so ∇B has an O(1) error at the edge that decays over a few cells.
  - It reproduces only *bilinear* functions exactly.
  - It agrees with `Spline2D` to rounding, not bit-for-bit.

### 2.5 Correction fit at level L ≥ 1

- Residual at the active centres: r_k = target(x_k) − S_{<L}(x_k).
- Collocation: Σ_{k′∈A_L} Δw_{k′} B_{k′}(x_k) = r_k.
- The matrix is a principal submatrix of T⊗T, with T = tridiag(1,4,1)/6. Its spectrum lies in (1/9, 1), so it is SPD with κ < 9 for any shape of Ω_L.
- Solve with sparse Cholesky, or with CG (rate ≈ 0.5 per iteration, ~47 iterations to 1e-14).
- One solve per level covers all clusters. All fields share the matrix.

**Evaluating S in the builder.** Evaluate each level's B-spline sum **directly, with that level's own spacing**, using vectorised basis evaluation (e.g. `scipy.interpolate.BSpline.design_matrix` per axis, as a tensor product), then add the levels. Never subdivide coarse weights to the fine grid and difference them there: that computes f_RR from O(|ψ|)-sized weights at h₂ and loses about 8 digits.

### 2.6 Rounding floor (double storage, double arithmetic)

The cell formula takes ψ_Rz from (c₀₀ − c₀₁ − c₁₀ + c₁₁)/h², so rounding grows like ε·|ψ_stored|/h_L².

Measured with the exact `interp2Dcomp.c` formula against 40-digit arithmetic (`scratchpad/double_floor.py`). The table shows the worst-case ψ_Rz error over a node, relative to R|B| ≈ 30 T·m:

| Case | h₀ | L0 | L1 | L2 |
|---|---|---|---|---|
| smooth, \|ψ\| ≈ 100 | 5 cm | 5e-13 | 1e-11 | 9e-10 |
| smooth, \|ψ\| ≈ 100 | 1 cm | 6e-12 | 4e-10 | 2e-8 |
| 10 MA coil 10 cm away | 5 cm / 1 cm | ≤ 2e-12 | ≤ 1e-10 | ≤ 1e-8 |
| ψ offset 1e4 (avoided by storing ψ − ψ_axis) | 1 cm | 8e-10 | 3e-8 | 2e-6 |

This is 4–6 orders of magnitude below the default tolerances (§3.3). The builder still checks the estimate 4ε·max|ψ_stored|/h_L² against `tol_∇B` and warns if they come within a factor of 100.

### 2.7 What "target" means

The builder takes `target(R, z) → (ψ, ψ_R, ψ_z, ψ_RR, ψ_Rz, ψ_zz, F, F_R, F_z, …)`.

- **Callable or high-resolution source:** refinement improves accuracy. This is what levels 1 and 2 are for.
- **Gridded EQDSK-like source:** the reference is `scipy.interpolate.RectBivariateSpline(kx=ky=3, s=0)` (not-a-knot) of the source. The tree can't beat that reference; its value is **compression**. The documentation must say so.

---

## 3. Builder (`a5py/physlib/quadtree2d.py`, NumPy + SciPy)

### 3.1 Inputs

- `target` (callable), or a source grid (wrapped as in §2.7)
- `rlim`, `zlim`, `nx0`, `ny0`
- `max_zoom` ∈ {0, 1, 2}
- tolerances (§3.3)
- `refine_regions`, `adaptive` (§3.6)
- `roi`
- `end_condition`
- `with_dbrz=False`
- `force_mask` per level: an exact topology, for the tests and expert use; only nesting is enforced
- `log2dim` (3; 2 for tests)

### 3.2 Algorithm: a fixpoint over all levels

```text
fit level 0 (§2.4)
seed Ω₁, Ω₂ from refine_regions ∩ D
repeat (cap ~10 passes):
    enforce grading (§2.3): dilate seeds; Ω₂ ⊂ erode(Ω₁, 3) by GROWING Ω₁
        (a level-1 cell in Ω₂ pulls every level-0 cell within 3 level-1 cells of it into Ω₁)
    recompute A₁, A₂ (erosion, §2.1); refit level 1, then level 2 (the global solves change)
    E = error of every leaf cell intersecting the ROI, measured on the stored representation
        (corner data + cell formula; exactly what C computes)
    for each leaf cell with E > tol:
        if it lies within 3 cells of an interior ∂Ω_L (L ≥ 1): grow Ω_L outward
            (add the level-(L−1) neighbours); allowed even at max_zoom
        elif level < max_zoom: add dilate(cell, w) to Ω_{L+1},
            w = 2 cells if the ∇B metric triggered the flag, else 1
        else: unmet
    if nothing changed: break
assert: no region's max error increased between passes
report every ROI leaf cell still above tol (level, location, metric, reason); never fail silently
```

Every set only grows, so the loop terminates.

### 3.3 Error metrics and default tolerances

Each cell is sampled at 4×4 Gauss–Legendre points **plus its 4 corners** and edge midpoints. A cubic spline's second-derivative error peaks at the knots.

| Metric | Definition | Default tol |
|---|---|---|
| e_ψ | \|δψ\| / \|ψ_sep − ψ_axis\| (controls ρ) | 1e-6 |
| e_B | \|δ**B**\| / \|**B**\|, with **B** = (B_R, B_φ, B_z) computed as the C code does | 1e-5 |
| e_∇B | L_ref · ‖δ(∂_R **B**, ∂_z **B**)‖ / \|**B**\|, with L_ref = 1 m | 1e-4 |

These are explicit defaults, to be tuned once on an ITER case in Phase 4.

### 3.4 Python evaluator

A vectorised NumPy port of the C lookup and kernel on the same arrays. It drives the error loop and all Phase-1 tests.

### 3.5 ROI

Flags are raised only for cells intersecting the ROI.
- Default ROI: the `Wall` contour plus a margin of at least the largest gyroradius expected in the run. The default margin is 5 cm (fusion alphas), because full-orbit and guiding-centre↔full-orbit transforms sample off the wall.
- The box must enclose the ROI with at least one level-0 cell to spare (§2.3).

### 3.6 Manual accuracy control

The user always decides how accurate the field is. Automatic refinement is a tool, not a requirement.

| Control | Effect |
|---|---|
| `nx0`, `ny0` | Base resolution everywhere. `max_zoom=0` gives a plain uniform grid, the drop-in equivalent of `Spline2D`. |
| `max_zoom` | Finest level allowed anywhere: 0, 1 or 2, i.e. h₀, h₀/8 or h₀/64. |
| `refine_regions` | A list of `(polygon in (R,z), level)` pairs, clipped to D. Every cell touching the polygon is refined to at least that level, e.g. "level 1 within 10 cm of the separatrix" or "level 2 around the X-point". The grading rules (§2.3) are applied on top, so the refined area can grow slightly beyond the polygon. |
| `adaptive` | `True` (default): after the manual regions, refine further wherever tolerances are not met, up to `max_zoom`. `False`: use only the manual regions. The error report is still produced. |
| tolerances | Per-metric targets for adaptive mode. |
| `force_mask` | The exact refined set per level. Grading is not enforced, only nesting. For tests and experts. |

The builder always writes an **accuracy report** into the HDF5 file: the achieved max error per metric and per level inside the ROI, unmet cells and the reason, node counts and memory.

---

## 4. Data format

### 4.0 What crosses the Python → C boundary

Python hands C four things: a few numbers describing the box, two lookup tables saying where the fine patches are, and two arrays of numbers. How Python arrived at the numbers (B-spline weights, active sets, refinement decisions) stays on the Python side and never crosses over.

1. **The box.** `rlim`, `zlim` (edges in R and z), `nx0`, `ny0` (coarse cells across and up), plus `psilimits` and `axisrz` as in `Spline2D`.
2. **The coarse grid, `c0`.** An ordinary grid of points over the whole box. At each point, for each field (ψ − ψ_axis, F), it stores 4 numbers: value, d²/dR², d²/dz², d⁴/dR²dz². Shape `(nx0+1, ny0+1, nfield, 4)`.
3. **The fine patches, `cn`.** A patch is a 9×9-point grid covering one coarser cell at 8× the resolution, with the same 4 numbers per point per field. Shape `(N1+N2, 9, 9, nfield, 4)`, all level-1 patches first, then all level-2 patches.
4. **Where the patches are, `root` and `tab1`.**
   - `root[i, j]`, one entry per coarse cell: −1 means "no patch, use the coarse grid"; otherwise the index of the level-1 patch covering that cell.
   - `tab1[p, k]`, one entry per cell of level-1 patch `p` (k = 8·i + j): −1 means "use patch p"; otherwise the index of the level-2 patch covering that cell.

```text
point (R,z) → coarse cell → root says −1?  → use c0
                                  else patch p → tab1 says −1? → use cn[p]
                                                         else  → use cn[q]
```

Rules:
- **A patch stores the actual field at its points, not a correction** to the coarser level. C never adds levels together; it finds the one cell containing the point and evaluates it (invariant I3, §2.2).
- All arrays are plain `int32` or `float64`, C-contiguous, indexed **(R first, z second)**, as in `spline2d.py` and `interp2Dcomp.c`.
- Second derivatives are in physical units (not scaled by h²), as in `interp2Dcomp.c`. A point shared by a coarse and a fine cell therefore holds the same four numbers at both levels.
- `tab1` holds global patch indices in [N1, N1+N2), so `cn` is indexed with a single base.

**The same data as a C struct** (one pointer per array, no packing; the HDF5 dataset `nnode` is `n1, n2`):

```c
#include <stdint.h>

#define QT_NPT    9    /* points per patch edge (8 cells + 1) */
#define QT_NCHILD 64   /* cells per patch (8 x 8)             */
#define QT_NCOEF  4    /* f, f_RR, f_zz, f_RRzz               */

typedef struct {
    /* 1. The box */
    int32_t nx0, ny0;        /* coarse cells in R and z                    */
    int32_t nfield;          /* 2 = (psi - psi_axis, F), 4 = + dB_R, dB_z   */
    int32_t n1, n2;          /* number of level-1 and level-2 patches      */
    double  rlim[2], zlim[2];
    double  psilimits[2], axisrz[2];

    /* 2. Coarse grid: [nx0+1][ny0+1][nfield][4] */
    double  *c0;

    /* 3. Fine patches: [n1+n2][9][9][nfield][4], level 1 first, then level 2 */
    double  *cn;

    /* 4. Where the patches are */
    int32_t *root;           /* [nx0][ny0]: -1 or level-1 patch index (0 .. n1-1)    */
    int32_t *tab1;           /* [n1][64]:   -1 or level-2 patch index (n1 .. n1+n2-1) */
} Quadtree2D;

/* coefficient c (0..3) of field k at coarse point (i, j) */
static inline double c0_at(const Quadtree2D *q, int i, int j, int k, int c) {
    return q->c0[(((size_t)i * (q->ny0 + 1) + j) * q->nfield + k) * QT_NCOEF + c];
}

/* coefficient c of field k at point (i, j) of patch p */
static inline double cn_at(const Quadtree2D *q, int p, int i, int j, int k, int c) {
    return q->cn[((((size_t)p * QT_NPT + i) * QT_NPT + j) * q->nfield + k) * QT_NCOEF + c];
}

/* which level-1 patch covers coarse cell (i0, j0)?  -1 = none */
static inline int32_t root_at(const Quadtree2D *q, int i0, int j0) {
    return q->root[(size_t)i0 * q->ny0 + j0];
}

/* which level-2 patch covers cell (i, j) of level-1 patch p?  -1 = none */
static inline int32_t tab1_at(const Quadtree2D *q, int p, int i, int j) {
    return q->tab1[(size_t)p * QT_NCHILD + i * 8 + j];
}
```

**Example:** a 4×4 coarse grid where cell (2, 1) is refined once, and cell (5, 3) of that patch is refined again.

```c
/* root: 4x4, all -1 except cell (2,1) -> patch 0 */
int32_t root[4 * 4] = {
    -1, -1, -1, -1,
    -1, -1, -1, -1,
    -1,  0, -1, -1,
    -1, -1, -1, -1,
};

/* tab1: 1 patch x 64 cells, all -1 except cell (5,3) -> patch 1 (= n1 + 0) */
int32_t tab1[1 * 64];
for (int k = 0; k < 64; k++) tab1[k] = -1;
tab1[5 * 8 + 3] = 1;

Quadtree2D q = {
    .nx0 = 4, .ny0 = 4, .nfield = 2, .n1 = 1, .n2 = 1,
    .rlim = {4.0, 8.0}, .zlim = {-2.0, 2.0},
    .c0   = c0_data,   /* 5*5*2*4   =  200 doubles, from HDF5 */
    .cn   = cn_data,   /* 2*9*9*2*4 = 1296 doubles, from HDF5 */
    .root = root,
    .tab1 = tab1,
};
```

C reads these arrays from HDF5 as they are. Packing them into one aligned buffer for the GPU (§4.3, §5.1) is done inside `_init` and does not change what Python writes. The Python evaluator (§3.4) reads the same arrays, so T4 tests the format itself.

### 4.1 HDF5 (datasets, following the existing `spline2d.py` convention)

Implemented by `a5py/data/bfield/quadtree2d.py` (`create_bfieldquadtree2d`). The counts nx0, ny0, nfield, N1 and N2 are not stored; they are read from the array shapes. A `format_version` dataset will be added when a second format exists (§9).

| Dataset | dtype | Shape |
|---|---|---|
| `rlim`, `zlim`, `axisrz`, `psilimits` | float64 | (2,) |
| `root` | int32 | (nx0, ny0): level-1 node id or −1 |
| `tab1` | int32 | (N1, 64): level-2 node id (stored as N1 + n2) or −1; k = 8·i + j |
| `c0` | float64 | (nx0+1, ny0+1, nfield, 4) |
| `cn` | float64 | (N1+N2, 9, 9, nfield, 4): level-1 nodes first, then level-2 |
| accuracy report, builder parameters, source provenance | | |

- The coefficient order is `(f, f_RR, f_zz, f_RRzz)`, as in `Spline2D`.
- Field order is ψ − ψ_axis, F, then optionally δB_R, δB_z.
- `format_version` leaves room for a later float-storage format (§9).

### 4.2 Node order

- Level 1 follows the Morton order of the parent level-0 cell.
- Level 2 is ordered by (parent, local Morton).

This is cheap; expect only a small gain.

### 4.3 C buffer (packed by `Quadtree2D_init`)

```text
[ root  int32  [nx0·ny0]                 ]   every section 64 B-aligned
[ tab1  int32  [max(1,N1)·64]            ]   dummy all −1 row if N1 = 0
[ c0    double [(nx0+1)(ny0+1)·S]        ]   S = 4·nfield doubles per corner point
[ cn    double [max(1,N1+N2)·81·S]       ]   dummy node if empty
```

- Fields are interleaved per corner point. With nfield = 2, a corner point is 64 B, **one cache line**.
- A node is 81 × 64 B = 5.2 KB, plus 256 B of table at level 1.
- Memory comes from a portable aligned-allocation helper that over-allocates and offsets; MSVC has no `aligned_alloc`.

---

## 5. C implementation

### 5.1 Structures (`src/include/interp_data.h`)

```c
#define QT2D_LOG2DIM  3
#define QT2D_DIM      (1 << QT2D_LOG2DIM)            /* 8 cells per node edge          */
#define QT2D_NPT      (QT2D_DIM + 1)                 /* 9 corner points per node edge  */
#define QT2D_NCHILD   (QT2D_DIM * QT2D_DIM)          /* 64                             */
#define QT2D_MAXZOOM  2
#define QT2D_SFINE    (QT2D_LOG2DIM * QT2D_MAXZOOM)  /* 6: finest bits per level-0 cell */

typedef struct {
    int32_t nx0, ny0, nfield;
    int32_t nnode[QT2D_MAXZOOM];        /* N1, N2                                    */
    int32_t imax, jmax;                 /* (nx0 << SFINE) - 1, (ny0 << SFINE) - 1    */
    double  rlim[2], zlim[2];
    double  scale[2];                   /* 1 / h₂ : world -> finest index            */
    double  h[QT2D_MAXZOOM + 1][2];     /* cell size per level (R, z)                */
    double  ih[QT2D_MAXZOOM + 1][2];    /* 1 / cell size per level                   */
    size_t  size, off_root, off_tab1, off_c0, off_cn;   /* bytes                     */
    unsigned char *buf;                 /* single aligned allocation                 */
    void   *raw;                        /* pointer to free                           */
} Quadtree2D;
```

- Scalars live in the struct, so hot code never reads them from `buf`.
- Sections are reached by **offset**. Mapping `buf[0:size]` attaches only `buf`. Interior pointers could be attached with zero-length sections, but offsets avoid that bookkeeping.

`src/include/bfield_data.h`:
- `BfieldQuadtree2D { real axisrz[2]; real psilimits[2]; int32_t with_dbrz; Quadtree2D tree; }`
- add `BFIELD_QUADTREE2D` at the **end** of `Bfield_type`
- add `BfieldQuadtree2D *quadtree2d;` after `stellarator` (just before `type`) in `Bfield`

`src/include/defines.h` and `src/ascot/coreapi/translate.c`:
- Add `DATA_BFIELD_QUADTREE2D_C` in its alphabetical slot in the file enum.
- Add `"./data/bfield_quadtree2d.c"` at the **same position** in `file_names[]`. The existing mismatch in that table is out of scope.
- Error codes stored in old result files shift by one after this slot, as with any new source file.

### 5.2 Lookup: fixed depth, branch-free, C11, double

```c
double rd = r, zd = z;
int err = !(rd >= q->rlim[0] && rd <= q->rlim[1] && zd >= q->zlim[0] && zd <= q->zlim[1]); /* NaN -> err */
double tR = err ? 0 : (rd - q->rlim[0]) * q->scale[0];     /* finest-index units */
double tz = err ? 0 : (zd - q->zlim[0]) * q->scale[1];
int32_t I = (int32_t)tR;  I = I < q->imax ? I : q->imax;   /* r == rmax clamps  */
int32_t J = (int32_t)tz;  J = J < q->jmax ? J : q->jmax;

const int32_t *root = (const int32_t *)(q->buf + q->off_root);
const int32_t *tab1 = (const int32_t *)(q->buf + q->off_tab1);
int32_t n1 = root[(I >> QT2D_SFINE) * q->ny0 + (J >> QT2D_SFINE)];
int32_t n2 = tab1[(size_t)(n1 < 0 ? 0 : n1) * QT2D_NCHILD
                  + (((I >> QT2D_LOG2DIM) & (QT2D_DIM-1)) << QT2D_LOG2DIM)
                  +  ((J >> QT2D_LOG2DIM) & (QT2D_DIM-1))];
n2 = n1 < 0 ? -1 : n2;                                     /* masked if no level-1 node */
int lev = (n1 >= 0) + (n2 >= 0);
int s   = QT2D_SFINE - QT2D_LOG2DIM * lev;                 /* 6, 3, 0 */
double p  = 1.0 / (double)(1 << s);                        /* exact power of two */
int32_t iL = I >> s, jL = J >> s;
double tx = tR * p - iL, ty = tz * p - jL;                 /* in [0,1] */
int32_t node = n2 >= 0 ? n2 : (n1 >= 0 ? n1 : 0);
const double *c = lev == 0
    ? c0 + ((size_t)iL * (q->ny0 + 1) + jL) * S
    : cn + ((size_t)node * QT2D_NPT * QT2D_NPT
            + (size_t)(iL & (QT2D_DIM-1)) * QT2D_NPT + (jL & (QT2D_DIM-1))) * S;
size_t sx = lev == 0 ? (size_t)(q->ny0 + 1) * S : (size_t)QT2D_NPT * S, sy = S;
double hR = q->h[lev][0], hz = q->h[lev][1], ihR = q->ih[lev][0], ihz = q->ih[lev][1];
```

- No loops and no divergent branches: every lane does the same two dependent `int32` loads.
- The `?:` on `c` evaluates only the chosen address. `q->h[lev]` indexes a uniform struct; on targets where that defeats vectorisation, replace it with a 3-way select.
- Fractional coordinates come from the full-precision `tR` scaled by an exact power of two. At rmax the clamp gives tx = 1 at every level.
- Out-of-range and NaN lanes are evaluated at a valid dummy point and flagged with `err`, following the `err ? 0 : n` pattern in `interp2Dcomp.c`.

### 5.3 Cell kernel (`src/ascot/utils/quadtree2d.c` + `interp.h`)

**`Spline2D` and `interp2Dcomp.c` are not modified by this work.** The tree gets its own `static inline`, GPU-declared kernel. It takes **the 16 already-loaded coefficients** plus the cell geometry, and uses the same compact-spline formulas as `Spline2D_eval_f` / `Spline2D_eval_f_df`, in `double`:

```c
void quadtree2d_cell_f   (double f[1],    const double c[16], double tx, double ty, double hx, double hy);
void quadtree2d_cell_f_df(double f_df[6], const double c[16], double tx, double ty,
                          double hx, double hy, double ihx, double ihy);
```

- 1/h is passed in, so the kernel does no division.
- T1 checks that it agrees with `Spline2D` on identical data.
- The formulas are duplicated, not shared. A later, separate change can merge the two once the tree has proven itself.

### 5.4 Physics wrapper (`src/ascot/data/bfield_quadtree2d.{h,c}`)

One lookup per call. Then, per field k:
- load 16 doubles from `c + 4k`, with corner (i+1, j) at `+sx` and (i, j+1) at `+sy`;
- run the double kernel;
- cast the results to `real` at the end. Offsets are computed in `size_t`.

Physics conventions are identical to `bfield_spline2d.c`:
- ψ = stored + `psilimits[0]`;
- B_R = −ψ_z/R, B_z = ψ_R/R, and the `b_db` terms copied from `BfieldSpline2D_eval_b_db`;
- B_φ = F/R and its derivatives (§1); add δB when `with_dbrz` is set (a uniform branch).

Functions:
- `_init`, `_free`;
- `_offload`: `GPU_MAP_TO_DEVICE(bfield->tree, bfield->tree.buf[0:bfield->tree.size])`;
- `_eval_psi`, `_eval_psi_dpsi`, `_eval_b`, `_eval_b_db`, `_eval_axisrz`;
- `case BFIELD_QUADTREE2D:` in every switch in `bfield.c`, including both `psilimits` switches.

### 5.5 `_init` validation

Return an error (never crash) unless all of the following hold:
- shapes and counts are consistent;
- nx0, ny0 ≥ 4 and `rlim[0] > 0`, because the code divides by R;
- `nx0·ny0`, `(nx0 << 6)`, `(ny0 << 6)` and `N1·64` fit in int32;
- every `root` entry is −1 or in [0, N1);
- every `tab1` entry is −1 or in [N1, N1+N2);
- every node is referenced exactly once;
- all coefficients are finite;
- `nfield` matches `with_dbrz`.

---

## 6. Performance design

### 6.1 Cost per `eval_b_db`

| | Current `BfieldSpline2D` | `BfieldQuadtree2D` |
|---|---|---|
| Index computations | 4 (one per field), ~6 divisions per field | 1, no divisions in the kernel |
| Dependent table loads | 0 | 2 (`root`, `tab1`) |
| Serial memory latencies before the math (GPU) | 1 | 3 (root → tab1 → coef) |
| Coefficient bytes | 4 fields × 4 corners × 32 B = 512 B, scattered | 4 corners × 64 B = 256 B, one line each |
| Fields evaluated | ψ, B_R, B_z, B_φ (B_R and B_z usually zero) | ψ, F (+ optional δB) |

Throughput should be on par with or better than today's `Spline2D`, mostly thanks to interleaving and skipping δB. The extra serial latency may matter on GPU. T8 separates these effects.

### 6.2 Memory (illustrative; to be replaced by measurements)

Assume an ITER-like box of 5.6 m × 10 m with `nx0 × ny0` = 112 × 200 (h₀ = 5 cm):
- Level 0: about 1.5 MB, plus a 90 KB root table.
- Refining a separatrix band, about 40 cm wide once dilation and margins are included and 25 m long, adds roughly 4000 level-1 nodes × 5.4 KB ≈ 22 MB, at h₁ = 6.25 mm.
- A uniform double compact grid at 6.25 mm would be about 92 MB.

Node edges are stored twice (81/64 ≈ 1.27×).

### 6.3 CPU SIMD and GPU

- §5.2–5.4 is straight-line code with selects, under `GPU_DECLARE_TARGET_SIMD_UNIFORM(bfield)`. Gathers are unavoidable, as for `Spline2D`.
- Typical trees (tens of MB) fit in the L2 of current data-centre GPUs.

### 6.4 Why there is no `ReadAccessor` in v1

- **No place to keep it.** `Bfield_eval_*(…, Bfield *bfield)` has no per-marker state, and there are about 69 call sites. A stack accessor lives for one lookup, so its hit rate is 0 %. Persisting one would change the API for every field type and the marker struct.
- **Wrong execution model.** In `omp simd` loops and SIMT warps, a per-lane hit/miss branch executes both paths under a mask.
- **Small payoff.** The best case saves two cache-resident loads.

Revisit only if profiling shows the table loads dominate. A fused `Bfield_eval_b_db_psi` is the cheaper first step, because the GC step calls `b_db` and then `psi` at the same point (`orbit_gc_cashkarp.c` ~288–297).

---

## 7. Verification and benchmarks

All tolerances are relative, normalised as in §3.3 (ψ by |ψ_sep − ψ_axis|, **B** by |**B**|, ∇**B** by |**B**|/1 m). Arithmetic is double unless stated otherwise.

| ID | Test | Pass criterion |
|---|---|---|
| T1 | The tree's cell kernel vs `Spline2D_eval_f_df` on identical corner data (a tree with `max_zoom=0` built on `Spline2D`'s own coefficients), 10⁶ random points, double build | agreement to ≤ 1e-14 relative. Not bit-identical, because the kernel receives 1/h precomputed and operation order may differ |
| T2 | Bicubic polynomial, forced refinement at both levels, not-a-knot, for several nx0/ny0 (4, odd, even, ≡ 0–7 mod 8) | Δw ≈ 0; ψ, **B**, ∇**B** ≤ 1e-10 |
| T2b | The same with `natural` | exact for a bilinear function only; documents the limitation |
| T3 | Seam continuity on forced trees: L0\|L1, L1\|L2, L0\|L2, hanging nodes, concave L-shapes, the box edge, refined cells next to the box edge. Non-polynomial targets: Solov'ev plus a tanh pedestal bump, plus a coil-like log term | jumps in f and its first and second derivatives at ±ε ≤ 10 × the §2.6 floor estimate |
| T3m | T2 and T3 rerun with `log2dim=2` (ratio 4) | same criteria |
| T3a | Grading (§2.3): (a) seam-ramp amplification in 2D, (b) Ω₂ starting 0, 1, 2, 3, 4 level-1 cells inside ∂Ω₁ | (a) factor measured and the dilation width confirmed; (b) with the 3-cell margin the ∇B error in the band ≤ the coarse error there |
| T4 | Python evaluator vs C on the same stored arrays | ≤ 1e-12 for ψ and **B**; ≤ 10 × the floor estimate for ∇**B** |
| T5 | Adaptive build (with and without `refine_regions`), then dense random sampling of the ROI | every metric ≤ tol except reported unmet cells; no region's max error increases between passes |
| T6 | Orbit tests against `PremadeMagneticField("iter-baseline")` for GC and FO Cash–Karp at the default `adaptive_tolerance_orbit = 1e-8` | E and P_φ conservation matching `Spline2D`; Cash–Karp rejections near seams not elevated. ∇·**B** from `b_db` is only a smoke test (zero by construction) |
| T7 | Edge cases: r = rmax, z = zmax, points on seams, NaN, ±inf, outside the box, nx0 = ny0 = 4, an empty tree (N1 = 0), `refine_regions` partly outside the box, `adaptive=False` | value within T2/T3 tolerances of the target, or `err` set; no out-of-bounds read under `-fsanitize=address,undefined` |
| T8 | Benchmarks on CPU (`omp simd`) and GPU: `psi`, `b`, `b_db` at random points, orbit-coherent points, and mixed-level lanes; plus an end-to-end orbit run time | ns/eval, bytes and max error against (a) current `BfieldSpline2D`, (b) the tree with `max_zoom=0` (isolates tree cost), (c) a uniform grid at accuracy matching the tree, if it fits |
| T9 | GPU vs CPU results on the same input | agreement to rounding; catches offload mapping errors |
| T10 | Single-precision build, driven by a small C test driver (a5py's ctypes use `c_double`) | results equal the double build's, rounded to float |

---

## 8. Phases and exit criteria

1. **Phase 0: cell kernel** (§5.3), with no changes to `Spline2D`. Exit: T1.
2. **Phase 1: Python reference.** Direct per-level evaluation, the HB builder with `force_mask` and `refine_regions`, grading rules, the NumPy evaluator. Exit: T2, T2b, T3, T3m, T3a.
   - **Measure and report:** produce error-against-memory curves for the tree vs a uniform grid (the tree with `max_zoom=0`, and today's `Spline2D` at matching resolutions) on an ITER case, with the input source we actually use. Write the results up as a short report, to be used when deciding how to proceed.
   - Any finding that would also benefit `Spline2D`, such as interleaved fields or skipping δB, goes into the report as an observation only. **`Spline2D` is not changed as part of this work.**
3. **Phase 2: C.** `Quadtree2D` packing and validation, lookup, `BfieldQuadtree2D`, dispatch, enum and `file_names[]` entries, and the input variant `a5py/data/bfield/quadtree2d.py`. The variant consists of:
   - a ctypes `Struct`;
   - `init_fun`;
   - HDF5 datasets as in §4.1;
   - `create_bfieldquadtree2d`.

   Register it in `a5py/data/bfield/__init__.py`:
   - a `_fields_` entry named exactly `quadtree2d`, between `stellarator` and `type`, because the type id is 1 + its index, matched by name;
   - the `BfieldType` union alias;
   - `CreateBfieldMixin`;
   - `__all__`.

   Add the variant to `tests/test_data/conf.py`. Exit: T4, T7, T9, T10.
4. **Phase 3: adaptive refinement.** Metrics, the fixpoint loop, ROI from `Wall`, the accuracy report. Exit: T5.
5. **Phase 4: physics validation, benchmarks and tolerance tuning.** Exit: T6, T8, with the numbers in the documentation.
6. **Phase 5 (optional, only if T8 justifies it):** a fused `b_db + psi` evaluation, then an accessor.

---

## 9. Open questions and deferred work

1. **Sources.** Will production inputs be gridded files (the tree means compression) or callable/high-resolution sources (the tree means accuracy)? This decides whether level 2 is useful, and it is the main input to the Phase-1 measurement report.
2. **Defaults.** Default `nx0`/`ny0` and ROI margin.
3. **Residual fields.** Keep `δB_R, δB_z`, or drop them until a use case appears?
4. **Float storage (deferred; `format_version` 2).** It halves memory and is worth revisiting only if T8 shows the cache footprint matters, or for 3D. Lessons from the prototypes, all in the scratchpad:
   - Plain float storage gives ~17 % ψ_Rz error at h₀/64.
   - A per-node bilinear reference brings this to ~1e-7–1e-6 for smooth fields. The reference must be computed inside the node's used region, then re-centred.
   - The floor is field-dependent: about 3e-5 near coils. A biquadratic reference (adding S_RR/2 and S_zz/2) is needed there.
   - Level 0 then also needs 8×8 blocks, because shared corners can't hold per-cell remainders.
5. **3D.** The same design extends to an octree with 8³ nodes, the size of a NanoVDB leaf. Compact 3D data has 8 coefficients per corner point, so 9³ × 8 × 8 B ≈ 47 KB per field per node. A 3D version probably needs float storage (item 4) or value-only leaves with stencil aprons, as NanoVDB uses.

## References

- D. R. Forsey, R. H. Bartels, *Hierarchical B-spline refinement*, SIGGRAPH 1988.
- R. Kraft, *Adaptive and linearly independent multilevel B-splines*, 1997.
- C. Giannelli, B. Jüttler, H. Speleers, *THB-splines: The truncated basis for hierarchical splines*, CAGD 29(7), 2012. Not needed here, because only the final function is stored.
- S. Lee, G. Wolberg, S. Y. Shin, *Scattered data interpolation with multilevel B-splines*, IEEE TVCG 1997.
- K. Museth, *NanoVDB: A GPU-friendly and portable VDB data structure for real-time rendering and simulation*, SIGGRAPH 2021 Talks; `NanoVDB.h` docs (`InternalData::mTable`, `ReadAccessor`).
