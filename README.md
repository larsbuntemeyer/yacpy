# yacpy

xESMF-style regridding of xarray data using [YAC](https://dkrz-sw.gitlab-pages.dkrz.de/yac/) interpolation weights.

YAC computes the weights; `yacpy` reads them out and applies them as a sparse matrix with scipy.

## Install

YAC and YAxt (with the YAC Python bindings) come from conda-forge:

```bash
conda create -n yac -c conda-forge yac yaxt numpy scipy xarray
conda activate yac
pip install -e . --no-deps
```

## Example

```python
import yacpy

src = yacpy.make_ds(72, 37)   # 5 degree global lat/lon test dataset
tgt = yacpy.make_ds(36, 19)   # 10 degree target grid

regridder = yacpy.Regridder(src, tgt, yacpy.nnn())
out = regridder(src)          # xarray.Dataset on the target grid
```

Datasets need `lat` and `lon` coordinates (degrees); other dimensions are kept.

## Methods

Each step mirrors the matching `yac.InterpolationStack.add_*` and passes its arguments through to YAC:
`average`, `conservative`, `nnn`, `dnn`, `ncc`, `rbf`, `hcsbb`, `spmap`, `creep`, `fixed`, `check`, `user_file`.

Pass a list to chain steps; later steps fill targets earlier ones could not:

```python
regridder = yacpy.Regridder(src, tgt, [yacpy.average(), yacpy.creep()])
```

Notes:

- `conservative`, `spmap` and `ncc` need cell-located data: `Regridder(src, tgt, yacpy.conservative(), location="cell")`. The default is `location="corner"`.
- `dnn` needs an explicit distance, e.g. `yacpy.dnn(search_distance_type=yac.DNNSearchDistanceType.FIXED, search_distance=0.5)`.
- `rbf` and `spmap` defaults give poor results on the test data; tune their parameters.
- Only one YAC instance can be alive per process; `Regridder` releases it after reading the weights.
