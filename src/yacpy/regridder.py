"""Regrid xarray Datasets and DataArrays with YAC weights applied via scipy."""

import itertools

import numpy as np
import scipy.sparse as sp
import xarray as xr
import yac

from .methods import Step, build_stack

_counter = itertools.count()


def make_ds(nlon, nlat):
    """Global regular lat/lon test dataset with an analytic field ``f``."""
    lon = np.linspace(0.0, 360.0, nlon, endpoint=False)
    lat = np.linspace(-90.0, 90.0, nlat)
    f = np.sin(np.deg2rad(lat))[:, None] + np.cos(np.deg2rad(lat))[:, None] * np.cos(np.deg2rad(lon))[None, :]
    return xr.Dataset({"f": (("lat", "lon"), f)}, coords={"lat": lat, "lon": lon})


def grid_global(d_lon, d_lat):
    """Global grid with 2D ``lon``/``lat`` centres and ``lon_b``/``lat_b`` bounds, in degrees."""
    lon_b = np.arange(-180.0, 180.0 + d_lon / 2, d_lon)
    lat_b = np.arange(-90.0, 90.0 + d_lat / 2, d_lat)
    lon, lat = (lon_b[:-1] + lon_b[1:]) / 2, (lat_b[:-1] + lat_b[1:]) / 2
    lon2d, lat2d = np.meshgrid(lon, lat)
    lon_b2d, lat_b2d = np.meshgrid(lon_b, lat_b)
    return xr.Dataset(
        coords={
            "lon": (("y", "x"), lon2d),
            "lat": (("y", "x"), lat2d),
            "lon_b": (("y_b", "x_b"), lon_b2d),
            "lat_b": (("y_b", "x_b"), lat_b2d),
        }
    )


def _spatial_dims(ds):
    """Dimension names of the horizontal grid, ordered (y, x)."""
    lon, lat = ds["lon"], ds["lat"]
    if lon.ndim == 1 and lat.ndim == 1:
        return lat.dims[0], lon.dims[0]
    if lon.ndim == 2 and lon.dims == lat.dims:
        return lon.dims
    raise ValueError(
        "lon and lat must both be 1D, or both 2D with identical dimensions"
    )


def _edges(centers, cyclic):
    half = np.diff(centers).mean() / 2
    if cyclic:
        return centers - half
    mid = (centers[1:] + centers[:-1]) / 2
    return np.concatenate([[centers[0] - half], mid, [centers[-1] + half]])


def _grid_points(name, ds, location):
    """Define the YAC grid for ``ds`` and return it with its points."""
    x, y = np.deg2rad(ds["lon"].values), np.deg2rad(ds["lat"].values)
    if location == "corner":
        vertices, cyclic, loc = (x, y), [True, False], yac.Location.CORNER
    elif "lon_b" in ds.coords or "lon_b" in ds:
        vertices = (np.deg2rad(ds["lon_b"].values), np.deg2rad(ds["lat_b"].values))
        cyclic, loc = [False, False], yac.Location.CELL
    elif x.ndim == 1:
        vertices = (_edges(x, True), np.clip(_edges(y, False), -np.pi / 2, np.pi / 2))
        cyclic, loc = [True, False], yac.Location.CELL
    else:
        raise ValueError("location='cell' on 2D grids needs lon_b/lat_b bounds")

    if x.ndim == 1:
        grid = yac.Reg2dGrid(name, *vertices, cyclic=cyclic)
    else:
        grid = yac.Curve2dGrid(name, *vertices, cyclic=[False, False])
    return grid, grid.def_points(loc, x, y)


def get_weights(src, tgt, stack, location="corner"):
    """Couple src to tgt in YAC and return its raw CSR weights plus objects to keep alive.

    ``location`` is ``"corner"`` (data at grid vertices) or ``"cell"`` (data at cell centres).
    """
    yac.def_calendar(yac.Calendar.PROLEPTIC_GREGORIAN)
    inst = yac.YAC()
    inst.def_datetime("2000-01-01T00:00:00", "2000-01-01T00:00:10")
    src_comp = inst.predef_comp("src")
    tgt_comp = inst.predef_comp("tgt")
    inst.def_comps()
    uid = next(_counter)
    src_name, tgt_name = f"src_grid_{uid}", f"tgt_grid_{uid}"

    src_grid, src_pts = _grid_points(src_name, src, location)
    tgt_grid, tgt_pts = _grid_points(tgt_name, tgt, location)
    src_field = yac.Field.create("f", src_comp, src_pts, 1, "1", yac.TimeUnit.SECOND)
    tgt_field = yac.Field.create("f", tgt_comp, tgt_pts, 1, "1", yac.TimeUnit.SECOND)

    inst.sync_def()
    inst.def_couple("src", src_name, "f", "tgt", tgt_name, "f",
                    "1", yac.TimeUnit.SECOND, yac.Reduction.TIME_NONE, stack,
                    use_raw_exchange=True)
    inst.enddef()

    raw = tgt_field.get_raw_interp_weights_data_csr()
    return raw, (inst, src_field, tgt_field, src_grid, tgt_grid)


class Regridder:
    """Regrid data from the ``src`` grid to the ``tgt`` grid.

    Grids are datasets with ``lon``/``lat`` in degrees, either 1D (rectilinear) or 2D (curvilinear,
    dimensions given by the coordinates). Cell bounds ``lon_b``/``lat_b`` are used if present.
    ``method`` is a ``yacpy.methods`` step, a sequence of steps, or a ``yac.InterpolationStack``.
    ``location`` is ``"corner"`` or ``"cell"``; conservative remapping requires ``"cell"``.
    Targets that no source point covers are NaN. A ``mask`` variable on ``tgt`` (0 = excluded) sets
    those targets to NaN. ``post_mask_source="domain_edge"`` drops the weights of source points on
    the outer edge of the source grid, which avoids nearest-neighbour extrapolation outside it.
    """

    def __init__(self, src, tgt, method, location="corner", post_mask_source=None):
        if location not in ("corner", "cell"):
            raise ValueError(f"location must be 'corner' or 'cell', got {location!r}")
        if post_mask_source not in (None, "domain_edge"):
            raise ValueError(f"post_mask_source must be None or 'domain_edge', got {post_mask_source!r}")
        if isinstance(method, yac.InterpolationStack):
            steps = []
        else:
            steps = [method] if isinstance(method, Step) else method
        if location != "cell" and any(getattr(s, "method", None) == "conservative" for s in steps):
            raise ValueError("conservative remapping requires location='cell'")
        self.src_dims = _spatial_dims(src)
        self.tgt_dims = _spatial_dims(tgt)
        self.n_src = int(np.prod([src.sizes[d] for d in self.src_dims]))
        self.tgt_shape = tuple(tgt.sizes[d] for d in self.tgt_dims)
        self.tgt_coords = {"lon": tgt["lon"].variable, "lat": tgt["lat"].variable}
        raw, (inst, src_field, tgt_field, *_) = get_weights(src, tgt, build_stack(method), location)

        # The buffer YAC fills holds only the source points the target needs; send 1-based global
        # indices to learn which grid point each slot corresponds to. The receive has to be posted
        # before the put, otherwise some methods leave the buffer empty.
        buf = np.zeros((1, int(raw.src_field_buffer_sizes[0])))
        tgt_field.get_raw(buf, asyn=True)
        src_field.put(np.arange(1, self.n_src + 1, dtype=np.float64).reshape(1, -1))
        tgt_field.wait()
        used = buf[0].astype(np.int64)[raw.src_idx.astype(np.int64)] - 1
        if (used < 0).any():
            raise RuntimeError("YAC did not deliver all source indices")

        indptr = raw.src_indptr.astype(np.int64)
        n_tgt = indptr.size - 1
        matrix = sp.csr_matrix((raw.weights, used, indptr), shape=(n_tgt, self.n_src))
        if post_mask_source == "domain_edge":
            edge = np.zeros([src.sizes[d] for d in self.src_dims], dtype=bool)
            edge[[0, -1], :] = True
            edge[:, [0, -1]] = True
            matrix = matrix @ sp.diags((~edge.ravel()).astype(float))
        if "mask" in tgt:
            tgt_mask = tgt["mask"].transpose(*self.tgt_dims).values.ravel() != 0
            matrix = sp.diags(tgt_mask.astype(float)) @ matrix
        else:
            tgt_mask = np.ones(n_tgt, dtype=bool)
        self.matrix = sp.csr_matrix(matrix)
        self.matrix.eliminate_zeros()
        # Targets without weights are NaN; targets YAC filled with a constant get that constant.
        self.fill_mask = np.diff(self.matrix.indptr) == 0
        self.fill = np.full(n_tgt, np.nan)
        start = 0
        for value, count in zip(raw.fixed_values, raw.num_tgt_per_fixed_value):
            idx = raw.tgt_idx_fixed[start : start + count].astype(np.int64)
            idx = idx[tgt_mask[idx]]
            self.fill[idx] = value
            self.fill_mask[idx] = True
            start += int(count)

    def target_mask(self):
        """1 where a target point receives data, else 0, shaped like the target grid."""
        return xr.DataArray(
            (~self.fill_mask).astype(int).reshape(self.tgt_shape), dims=self.tgt_dims
        )

    def _apply(self, da):
        da = da.transpose(..., *self.src_dims)
        lead = da.shape[:-2]
        out = da.values.reshape(-1, self.n_src) @ self.matrix.T
        out[:, self.fill_mask] = self.fill[self.fill_mask]
        return out.reshape(*lead, *self.tgt_shape)

    def _regrid_da(self, da):
        dims = (*[d for d in da.dims if d not in self.src_dims], *self.tgt_dims)
        return xr.DataArray(self._apply(da), dims=dims, name=da.name, attrs=da.attrs)

    def _kept_coords(self, obj):
        return {
            k: v for k, v in obj.coords.items() if not set(v.dims) & set(self.src_dims)
        }

    def __call__(self, obj):
        if isinstance(obj, xr.DataArray):
            out = self._regrid_da(obj)
            return out.assign_coords({**self._kept_coords(obj), **self.tgt_coords})
        data = {
            name: self._regrid_da(da)
            for name, da in obj.data_vars.items()
            if set(self.src_dims) <= set(da.dims)
        }
        return xr.Dataset(data, coords={**self._kept_coords(obj), **self.tgt_coords})
