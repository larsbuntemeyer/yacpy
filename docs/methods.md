# Methods and xESMF

`yacpy` mirrors the usage of [xESMF](https://xesmf.readthedocs.io): build a regridder from two grids, then call it on a `Dataset` or `DataArray`. The difference is the method argument, which describes a YAC interpolation instead of an ESMF method name.

## Choosing a method

| xESMF method | yacpy | `location` | Note |
|---|---|---|---|
| `bilinear` | `yacpy.average("AVG_BARY")` | `"corner"` | YAC has no bilinear method; barycentric weights are the closest. |
| `nearest_s2d` | `yacpy.nnn()` | `"corner"` | |
| `conservative` | `yacpy.conservative()` | `"cell"` | Needs cell bounds. |

Other YAC methods are available too: `average`, `dnn`, `ncc`, `rbf`, `hcsbb`, `spmap`, `creep`, `fixed`, `check` and `user_file`. See the [API reference](api.md) for the arguments, which yacpy translates into YAC Core configuration.

```python
import yacpy

regridder = yacpy.Regridder(src, tgt, yacpy.nnn())
out = regridder(src)
```

## Bilinear

YAC has no bilinear method. The closest is `average` with barycentric weights. According to the [YAC documentation](https://dkrz-sw.gitlab-pages.dkrz.de/yac/d0/d3a/interp_method_avg.html), it first splits the source cell into triangles, finds the triangle that contains the target point, and computes the weights from the point's barycentric coordinates in that triangle. YAC works with grids made of arbitrary polygons, such as unstructured meshes, while bilinear interpolation is defined on quadrilaterals. The YAC documentation does not say why there is no bilinear method.

On a rectangular cell, barycentric and bilinear weights are not the same. On the real air temperature field of the [rectilinear example](examples/rectilinear_grid.ipynb) the two differ by up to about 2.4 K, while on a smooth test field both have the same error.

Pass a list to chain methods. Later steps fill the targets that earlier steps could not:

```python
regridder = yacpy.Regridder(src, tgt, [yacpy.average(), yacpy.creep()])
```

## Interpolation stacks

The `method` argument of `Regridder` is a YAC *interpolation stack*: an ordered list of methods. All target points go to the first method, and the points it cannot handle go to the next one, until the end of the stack. A single method is a stack of one. `yacpy.build_stack` turns the method helpers into a YAC Core stack. You can also construct one directly with `yac.core.InterpolationStack` and `yac.core.InterpMethodConfig`; MCI `yac.InterpolationStack` objects cannot be passed to the Core backend. The [interpolation stacks example](examples/interpolation_stacks.ipynb) demonstrates both routes and reproduces the stacks from YAC's docs. It also notes that YAC 3.22.1 rejects `enforced_conservation` for second-order conservative remapping and that Python Core `spmap` distances are radians, while YAC YAML uses degrees.

## Where the data live

`location="corner"` treats the data as living on the grid points, `location="cell"` at the cell centres. `conservative`, `ncc` and `spmap` need `"cell"`; asking for `conservative` with `"corner"` raises an error, because YAC would otherwise abort the whole process.

## Grids

The input and output grids are datasets with `lon` and `lat` coordinates in degrees:

- 1D `lon` and `lat` along different dimensions describe a rectilinear grid.
- 2D `lon` and `lat` with identical dimensions describe a curvilinear grid. The dimensions can have any name.
- 1D `lon` and `lat` along the *same* dimension describe an unstructured grid, a list of points. It also needs a variable `cell_vertices` with dimensions `(cell, nv)`, which holds for each cell the indices of its vertices (starting at 0, `-1` pads shorter rows). With `location="corner"` the vertices are the `lon`/`lat` points themselves. With `location="cell"`, `lon` and `lat` are the cell centres and the vertices are given by `lon_b` and `lat_b`. See the [unstructured grid example](examples/unstructured_grid.ipynb).
- `lon_b` and `lat_b` give the cell bounds, as in xESMF. They are needed for `location="cell"` on 2D grids; on 1D rectilinear grids they are derived from the cell centres if missing.

`yacpy.grid_global` makes a global grid with 2D centres and bounds, like `xe.util.grid_global`.

## Masks and unmapped points

Target points that no source point covers are NaN. xESMF needs `unmapped_to_nan=True` for this; here it is always on.

A variable called `mask` in the target dataset excludes points where it is 0. `regridder.target_mask()` returns 1 where a target point receives data, similar to `xe.smm.gen_mask_from_weights`.

`post_mask_source="domain_edge"` is deprecated. YAC Core applies it as a source mask before computing weights; it does not remove computed weights and may not prevent extrapolation with unbounded `nnn`. Prefer a distance-limited method such as `dnn(search_distance_type="FIXED", search_distance=...)`; the fixed search distance is in radians.

## Differences from xESMF

- `periodic` is detected instead of being a required choice: a 1D source grid is treated as periodic in longitude if its longitudes cover the full circle, so a regional grid is not wrapped around. Pass `periodic=True` or `periodic=False` to override. 2D grids are never periodic.
- No `locstream` input, weight files (`filename`, `reuse_weights`) or `skipna`.
- `dnn` needs an explicit distance for node/edge targets, for example `yacpy.dnn(search_distance_type="FIXED", search_distance=0.5)`.
- The defaults of `rbf` and `spmap` gave poor results on a global test field; tune their parameters.
- YAC Core initializes MPI and YAxt when first imported. Do not initialize the MCI `yac.YAC` interface in the same process.
