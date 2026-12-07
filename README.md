# yacpy

> [!WARNING]
> This project is an early prototype. The API may change without notice, there is no automated test suite yet, and the results have only been checked on test cases and the example notebooks. Validate the output against a reference, for example xESMF, before relying on it for real work.

xESMF-style regridding of xarray data using [YAC](https://dkrz-sw.gitlab-pages.dkrz.de/yac/) interpolation weights.

Documentation: https://larsbuntemeyer.github.io/yacpy/

YAC Core computes and applies the interpolation weights directly; `yacpy` provides the xarray-facing grid and data handling.

## Install

YAC and YAxt (with the YAC Python bindings) come from conda-forge:

```bash
conda create -n yac -c conda-forge yac yaxt numpy xarray
conda activate yac
pip install -e . --no-deps
```

Many big thanks to [Joseph H Kennedy](https://github.com/jhkennedy) for making yac (and yaxt) available through conda!

## Example

```python
import yacpy

src = yacpy.make_ds(72, 37)   # 5 degree global lat/lon test dataset
tgt = yacpy.make_ds(36, 19)   # 10 degree target grid

regridder = yacpy.Regridder(src, tgt, yacpy.nnn())
out = regridder(src)          # xarray.Dataset on the target grid
```

Datasets need `lat` and `lon` coordinates (degrees); other dimensions are kept.

## Curvilinear grids

`lon`/`lat` can also be 2D (any dimension names), for source and target. Pass `lon_b`/`lat_b` cell bounds for `location="cell"`. Targets no source covers are NaN. This mirrors the [xESMF curvilinear example](https://xesmf.readthedocs.io/en/stable/notebooks/Curvilinear_grid.html):

```python
import xarray as xr, yacpy

ds = xr.tutorial.open_dataset("rasm").rename({"xc": "lon", "yc": "lat"})
ds_out = yacpy.grid_global(5, 4)  # 2D lon/lat and lon_b/lat_b
regridder = yacpy.Regridder(ds, ds_out, yacpy.average("AVG_BARY"))
tair_out = regridder(ds["Tair"])  # DataArrays and Datasets both work
```

The demo data needs `pooch`, `netcdf4` and `cftime`.

## Methods

Each step maps to a YAC Core interpolation method:
`average`, `conservative`, `nnn`, `dnn`, `ncc`, `rbf`, `hcsbb`, `spmap`, `creep`, `fixed`, `check`, `user_file`.

Pass a list to chain steps; later steps fill targets earlier ones could not:

```python
regridder = yacpy.Regridder(src, tgt, [yacpy.average(), yacpy.creep()])
```

Notes:

- `conservative`, `spmap` and `ncc` need cell-located data: `Regridder(src, tgt, yacpy.conservative(), location="cell")`. The default is `location="corner"`.
- `dnn` needs an explicit distance, e.g. `yacpy.dnn(search_distance_type="FIXED", search_distance=0.5)`.
- `rbf` and `spmap` defaults give poor results on the test data; tune their parameters.
- `yacpy` uses YAC Core; do not initialize YAC's higher-level MCI `yac.YAC` interface in the same process.

## References

Hanke, M., Dreier, N.-A., Redler, R., and Piacentini, A.: YAC v3.19.0: scalable online interpolation and flexible coupling for Earth system models, EGUsphere [preprint], https://doi.org/10.5194/egusphere-2026-5008, 2026.

## AI assistance

AI was used to inspect the YAC Python API and to translate it into an interface similar and familiar to [xESMF](https://xesmf.readthedocs.io). The work was done with GitHub Copilot in VS Code (Claude Sonnet 5.5).
