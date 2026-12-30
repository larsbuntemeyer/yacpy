# yacpy project status

Evaluation date: 2026-12-30

Environment used for the evaluation: conda env `yac` with YAC 3.22.1, numpy 2.5.5,
xarray 2026.9.0, dask 2026.11.0 and xESMF 0.9.2 (Python 3.15), on macOS.

## Summary

yacpy is a promising early prototype. The xESMF-style API is clean, and the results are
accurate for rectilinear, curvilinear and unstructured grids when data is on grid points.
Before yacpy can be used for production workflows it needs broader tests, dask support,
weight persistence, and a fix for one pitfall in conservative remapping with unstructured
grids.

| Question | Assessment |
|---|---|
| Useful? | Yes. Brings YAC's methods (hcsbb, creep, fallback stacks, rbf, spmap) and native unstructured support to xarray without ESMF. |
| Mature? | No. Version 0.0.1, about 700 lines of code, 5 tests, no dask support, no weight files. |
| Works on unstructured grids? | Mostly. Data on vertices works well. `conservative()` with default settings between an unstructured grid and a 1D lat/lon grid returns mostly NaN. |
| Efficient? | Computing and applying weights is fast (faster than xESMF in the tested case), but everything runs on one process and in memory. |

## Project facts

- About 700 lines of Python in `src/yacpy` (`_core.py`, `regridder.py`, `methods.py`).
- 25 commits; CI runs pytest with YAC installed from conda-forge (`.github/workflows/tests.yml`).
- Documentation built with mkdocs, with notebooks for rectilinear, curvilinear, unstructured,
  interpolation stacks and an xESMF benchmark.
- Test suite: 5 tests, all passing (`python -m pytest -q`, 3.5 s).

## Results

### Accuracy

The test field was `f = 2 + cos(lat)^2 * cos(2 lon)` on global grids.

| Case | Method | Max abs. error | NaN targets |
|---|---|---|---|
| Rectilinear 1° → 2.5° | `nnn()` | 8.7e-3 | 0 |
| Rectilinear 1° → 2.5° | `average("AVG_BARY")` | 1.7e-4 | 0 |
| Rectilinear 1° → 2.5° | `hcsbb()` | 7.2e-4 | 0 |
| Rectilinear 1° → 3°, `location="cell"` | `conservative()` | global mean 2.0000000000 → 2.0000000000 | 0 |

### Unstructured grids

The test mesh had 72 × 35 vertices covering latitudes -85° to 85°, triangulated into 4896 cells,
with wrap-around in longitude.

| Case | Method | Result |
|---|---|---|
| Triangle vertices → rectilinear 2° | `average("AVG_BARY")`, `nnn()` | Accurate; NaN only at latitudes ±87° and ±89°, which lie outside the mesh (correct) |
| Rectilinear 1° → triangle vertices | `average("AVG_BARY")` | Max error 2.3e-4, no NaN |
| Triangle cells → rectilinear 5° (1D lat/lon) | `conservative()` | **2448 / 2592 targets NaN** |
| Triangle cells → rectilinear 5° (1D lat/lon) | `conservative(partial_coverage=True)` | 0 NaN, max error 9.5e-3 |
| Rectilinear 5° (1D lat/lon) → triangle cells | `conservative()` | **2304 / 4896 targets NaN** |
| Same 5° grid as 2D (`grid_global`) → triangle cells | `conservative()` | 0 NaN |
| Triangle cells → same 5° grid as 2D | `conservative()` | 144 NaN (polar rows outside the mesh, correct) |
| Triangle cells → rectilinear 5° | `nnn()` | 0 NaN, max error 2.9e-2 (\|lat\| < 75°) |

**Diagnosis.** 1D lat/lon grids are built with `BasicGrid.reg_2d_new`, whose cell edges in
latitude follow latitude circles. Unstructured and 2D grids use great-circle edges. Pairing the
two makes YAC treat many target cells as not fully covered, so with the default
`partial_coverage=False` they become NaN. The unstructured example notebook avoids this only
because its target grid is 2D.

**Other unstructured limitations**

- `lon_b`/`lat_b` for unstructured `location="cell"` must be a flat list of vertices
  indexed by `cell_vertices`. CF/xESMF-style `(cell, nv)` bounds fail with the unclear error
  `ValueError: Buffer has wrong number of dimensions (expected 1, got 2)`.
- Coordinates must be in degrees, and connectivity must be 0-based with `-1` padding. ICON
  files (radians, 1-based `vertex_of_cell` with shape `(nv, cell)`) need manual conversion.
- `post_mask_source="domain_edge"` is not available for unstructured grids (it is deprecated
  anyway).

### Performance

| Task | yacpy | xESMF |
|---|---|---|
| Compute weights, 0.25° → 1°, bilinear (`AVG_BARY`) | 1.6 s | 6.4 s |
| Apply weights to 50 time steps | 0.04 s | 0.14 s |
| Compute weights, `nnn`, 0.25° → 0.1° (6.5 M target points) | 15.4 s | not run |

Limitations:

- Weights are computed on a single process; YAC's MPI parallelism is not used.
- `Regridder.__call__` loads the full input into memory (`da.values`) and works in float64.
  Dask-backed input is computed eagerly, and the output is not lazy.
- Weights cannot be saved to file, so they are recomputed in every session. The
  `user_file` step can read weight files but not write them.
- A YAC interpolation object is cached for each distinct leading-dimension size, which may
  use a lot of memory for many different input shapes.

### Robustness and usability

- An uncaught Python exception ends in `MPI_Abort`, and scripts print
  `Error in sys.excepthook` messages at shutdown.
- The README warning says "there is no automated test suite yet", which is outdated.
- If `src` is a Dataset with a `mask` variable, the mask is also regridded as a data variable.
- Tests only check shapes, finiteness and masking. They don't check accuracy, conservation,
  the methods `conservative`, `hcsbb`, `dnn`, `ncc`, `rbf`, `spmap`, `creep`, `check`,
  `user_file`, curvilinear grids, or unstructured cell data.

## Suggested next steps

### 1. Correctness (high priority)

1. **Conservative remapping between 1D lat/lon and unstructured grids.** Choose one:
   - when either grid is unstructured or curvilinear, build 1D lat/lon grids as 2D
     (great-circle edges);
   - add a `lat_circle_edges`/`grid_type` option and warn when edge types differ;
   - at least document the issue and recommend `partial_coverage=True` or 2D grids.
   Add a regression test with a global triangle mesh.
2. **Accept CF-style bounds** `(cell, nv)` for unstructured grids: deduplicate vertices
   (e.g. `np.unique` on rounded lon/lat pairs) to build the connectivity, and give clear
   errors for unsupported shapes.
3. **Validate inputs early:** degrees vs. radians (warn if `abs(lon).max() <= 2π`),
   connectivity indices in range, and matching sizes of `mask` and the grid.

### 2. Test suite

1. Accuracy tests with analytic fields for each method, with error tolerances.
2. Conservation tests (global integral) for `conservative` on rectilinear, curvilinear and
   unstructured grids.
3. Comparison tests against xESMF (optional dependency, skipped if not installed).
4. Tests for each `Step` and its argument handling (`_core_step` aliases and enums).
5. Coverage reporting in CI.

### 3. Performance and scalability

1. **Dask support:** wrap the call in `xr.apply_ufunc(..., dask="parallelized")`,
   chunked over non-spatial dimensions, so large datasets stay lazy.
2. **Weight persistence:** write weights to a file (e.g. a YAC weight file readable by
   `user_file`, or an SCRIP/xESMF-compatible netCDF) and add a `filename`/`reuse_weights`
   option like xESMF's.
3. Keep float32 data in float32 during interpolation if YAC supports it, to halve memory.
4. Benchmark very large grids (e.g. ICON R2B9, 0.1° ocean) and document memory and time.
   If needed, look into MPI-parallel weight computation.

### 4. Usability

1. Add `yacpy.from_icon(ds)` (or a cf_xarray/UGRID-based reader) that converts radians,
   1-based and transposed connectivity, and builds `cell_vertices`/`lon_b`/`lat_b`.
2. Look into avoiding `MPI_Abort` on Python exceptions (excepthook handling).
3. Don't regrid the `mask` variable as data, and expose a source-mask option like xESMF's.
4. Update the README warning: tests and CI exist now, and mention the known
   conservative/unstructured pitfall.

### 5. Release

1. Add a changelog, versioning (e.g. `setuptools_scm`) and a license file if missing.
2. Publish to PyPI and conda-forge once dask support and weight persistence are in place,
   so users can install it with one command.
