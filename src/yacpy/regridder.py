"""Regrid xarray Datasets and DataArrays with YAC weights applied via scipy."""

import itertools
from types import SimpleNamespace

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


def _is_unstructured(ds):
    """Whether ``lon`` and ``lat`` are 1D along the same dimension (a list of points)."""
    lon, lat = ds["lon"], ds["lat"]
    return lon.ndim == 1 and lat.ndim == 1 and lon.dims == lat.dims


def _spatial_dims(ds):
    """Dimension names of the horizontal grid, ordered (y, x), or (cell,) if unstructured."""

    lon, lat = ds["lon"], ds["lat"]
    if _is_unstructured(ds):
        return (lon.dims[0],)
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


def _is_global(lon):
    """Whether 1D longitudes in degrees cover the full circle."""
    if lon.size < 2:
        return False
    step = abs(np.diff(lon).mean())
    return bool(abs(abs(lon[-1] - lon[0]) + step - 360.0) < 0.1 * step)


def _resolve_periodic(ds, periodic):
    if _is_unstructured(ds):
        return False
    if periodic is not None:
        return bool(periodic)
    lon = ds["lon"]
    return lon.ndim == 1 and _is_global(lon.values.astype(float))


def _unstructured_grid(name, ds, location):
    """Define an unstructured YAC grid from ``cell_vertices`` and return it with its points."""
    if "cell_vertices" not in ds:
        raise ValueError("unstructured grids need a 'cell_vertices' variable")
    x, y = np.deg2rad(ds["lon"].values.astype(float)), np.deg2rad(
        ds["lat"].values.astype(float)
    )
    connectivity = np.asarray(ds["cell_vertices"].values)
    if connectivity.ndim != 2:
        raise ValueError(
            "'cell_vertices' must have dimensions (cell, vertices per cell)"
        )
    valid = connectivity >= 0  # negative entries pad cells with fewer vertices
    if location == "corner":
        vertex_x, vertex_y, loc = x, y, yac.Location.CORNER
    else:
        if "lon_b" not in ds or "lat_b" not in ds:
            raise ValueError(
                "location='cell' on unstructured grids needs lon_b/lat_b vertices"
            )
        if x.size != connectivity.shape[0]:
            raise ValueError("location='cell' needs one lon/lat point per cell")
        vertex_x = np.deg2rad(ds["lon_b"].values.astype(float))
        vertex_y = np.deg2rad(ds["lat_b"].values.astype(float))
        loc = yac.Location.CELL
    grid = yac.UnstructuredGrid(
        name,
        valid.sum(axis=1).astype(np.intc),
        vertex_x,
        vertex_y,
        connectivity[valid].astype(np.intc),
    )
    return grid, grid.def_points(loc, x, y)


def _grid_points(name, ds, location, periodic=None):
    """Define the YAC grid for ``ds`` and return it with its points."""
    if _is_unstructured(ds):
        return _unstructured_grid(name, ds, location)
    lon = ds["lon"].values.astype(float)
    x, y = np.deg2rad(lon), np.deg2rad(ds["lat"].values.astype(float))
    periodic = _resolve_periodic(ds, periodic)
    if location == "corner":
        vertices, cyclic, loc = (x, y), [periodic, False], yac.Location.CORNER
    elif "lon_b" in ds.coords or "lon_b" in ds:
        vertices = (np.deg2rad(ds["lon_b"].values), np.deg2rad(ds["lat_b"].values))
        cyclic, loc = [False, False], yac.Location.CELL
    elif x.ndim == 1:
        vertices = (
            _edges(x, periodic),
            np.clip(_edges(y, False), -np.pi / 2, np.pi / 2),
        )
        cyclic, loc = [periodic, False], yac.Location.CELL
    else:
        raise ValueError("location='cell' on 2D grids needs lon_b/lat_b bounds")

    if x.ndim == 1:
        grid = yac.Reg2dGrid(name, *vertices, cyclic=cyclic)
    else:
        grid = yac.Curve2dGrid(name, *vertices, cyclic=cyclic)
    return grid, grid.def_points(loc, x, y)


def get_weights(src, tgt, stack, location="corner", periodic=None):
    """Let YAC compute the interpolation weights between two grids.

    Low-level helper behind `Regridder`. It sets up a YAC coupling between the grids and
    returns the raw weights as YAC reports them, before they are turned into a sparse matrix.

    Parameters
    ----------
    src, tgt : xarray.Dataset
        Source and target grids with ``lon`` and ``lat`` coordinates in degrees, as for
        `Regridder`.
    stack : yac.InterpolationStack
        The interpolation method, see `yacpy.build_stack`.
    location : {"corner", "cell"}, default "corner"
        Whether the data live on the grid points (``"corner"``) or at cell centres (``"cell"``).
    periodic : bool, optional
        Whether the 1D source grid wraps around in longitude. By default it is detected from
        the longitudes.

    Returns
    -------
    raw : yac.RawInterpWeights
        Weights as a list of source points per target point, with the target indices in
        ``wgt_tgt_idx``. Source indices refer to a buffer YAC fills with the source points it
        needs, not to the source grid itself; `Regridder` translates them.
    keep_alive : tuple
        The YAC instance, source and target fields and grids. They must stay alive while the
        fields are used, and only one YAC instance can exist per process, so release them
        before calling this function again.
    """

    yac.def_calendar(yac.Calendar.PROLEPTIC_GREGORIAN)
    inst = yac.YAC()
    inst.def_datetime("2000-01-01T00:00:00", "2000-01-01T00:00:10")
    src_comp = inst.predef_comp("src")
    tgt_comp = inst.predef_comp("tgt")
    inst.def_comps()
    uid = next(_counter)
    src_name, tgt_name = f"src_grid_{uid}", f"tgt_grid_{uid}"

    src_grid, src_pts = _grid_points(src_name, src, location, periodic)
    tgt_grid, tgt_pts = _grid_points(tgt_name, tgt, location)
    src_field = yac.Field.create("f", src_comp, src_pts, 1, "1", yac.TimeUnit.SECOND)
    tgt_field = yac.Field.create("f", tgt_comp, tgt_pts, 1, "1", yac.TimeUnit.SECOND)

    inst.sync_def()
    inst.def_couple("src", src_name, "f", "tgt", tgt_name, "f",
                    "1", yac.TimeUnit.SECOND, yac.Reduction.TIME_NONE, stack,
                    use_raw_exchange=True)
    inst.enddef()

    raw = tgt_field.get_raw_interp_weights_data()
    if isinstance(raw, dict):
        raw = SimpleNamespace(**raw)
    return raw, (inst, src_field, tgt_field, src_grid, tgt_grid)


class Regridder:
    """Regrid data from one grid to another, with weights computed by YAC.

    Works like `xesmf.Regridder`: build the regridder once from the two grids, then call it on
    a `xarray.Dataset` or `xarray.DataArray` as often as needed. The interpolation weights are
    computed by YAC, stored as a scipy sparse matrix and applied with a matrix product.

    Parameters
    ----------
    src, tgt : xarray.Dataset
        Input and output grids. They need ``lon`` and ``lat`` coordinates in degrees. Both 1D
        along different dimensions is a rectilinear grid; both 2D with identical dimensions is a
        curvilinear grid (the dimensions can have any name, for example ``y`` and ``x``); both 1D
        along the same dimension is an unstructured grid, which also needs a ``cell_vertices``
        variable with dimensions ``(cell, nv)`` holding the vertex indices of each cell (``-1``
        pads shorter rows). Cell bounds ``lon_b`` and ``lat_b`` are used if present, like in
        xESMF; they are required for ``location="cell"`` on 2D and unstructured grids (there they
        are the vertex coordinates). A variable called ``mask`` in ``tgt`` excludes points where
        it is 0.
    method : yacpy.methods.Step, sequence of Step, or yac.InterpolationStack
        The interpolation method, for example ``yacpy.nnn()`` or ``yacpy.conservative()``. A
        sequence is tried in order, and later steps fill the targets earlier steps cannot,
        for example ``[yacpy.average(), yacpy.creep()]``. YAC has no bilinear method; the
        closest is ``yacpy.average(yac.AverageReductionType.AVG_BARY)``.
    location : {"corner", "cell"}, default "corner"
        Where the data live: on the grid points (``"corner"``, what xESMF does for bilinear and
        nearest-neighbour) or at the cell centres (``"cell"``, what xESMF does for
        conservative). ``conservative`` requires ``"cell"``.
    post_mask_source : {None, "domain_edge"}, default None
        With ``"domain_edge"``, the weights of the outermost source points are removed after
        they are computed. This stops nearest-neighbour interpolation from extrapolating beyond
        a regional source grid, at the cost of losing the data at the edge. Same as in xESMF.
    periodic : bool, optional
        Whether the 1D source grid wraps around in longitude, like ``periodic`` in xESMF. By
        default this is detected: a grid is periodic if its longitudes cover the full circle.
        2D grids are never periodic.

    Attributes
    ----------
    matrix : scipy.sparse.csr_matrix
        The weights, with shape (number of target points, number of source points).
    periodic : bool
        Whether the source grid was treated as periodic in longitude.

    Notes
    -----
    Target points that no source point covers are NaN. xESMF needs ``unmapped_to_nan=True`` for
    this; here it is always the case. Source values that are NaN propagate to every target
    point that uses them. The output keeps the floating point precision of the input.

    Calling the regridder with ``keep_attrs=True`` keeps the attributes of the input; the
    output always gets a ``regrid_method`` attribute. Not supported: ``locstream`` input,
    weight files (``filename``, ``reuse_weights``), and ``skipna``.

    Only one YAC instance can exist per process. It is released once the weights have been
    read, so several regridders can be created one after the other.

    Examples
    --------
    >>> import yac, yacpy
    >>> src, tgt = yacpy.make_ds(72, 37), yacpy.make_ds(36, 19)
    >>> regridder = yacpy.Regridder(src, tgt, yacpy.nnn())
    >>> out = regridder(src)

    Conservative regridding needs data at cell centres:

    >>> regridder = yacpy.Regridder(src, tgt, yacpy.conservative(), location="cell")
    """

    def __init__(
        self, src, tgt, method, location="corner", post_mask_source=None, periodic=None
    ):
        if location not in ("corner", "cell"):
            raise ValueError(f"location must be 'corner' or 'cell', got {location!r}")
        if post_mask_source not in (None, "domain_edge"):
            raise ValueError(f"post_mask_source must be None or 'domain_edge', got {post_mask_source!r}")
        if isinstance(method, yac.InterpolationStack):
            steps = []
            self.method = "custom interpolation stack"
        else:
            steps = [method] if isinstance(method, Step) else list(method)
            self.method = "+".join(s.method for s in steps)
        self.location = location
        self.periodic = _resolve_periodic(src, periodic)
        if location != "cell" and any(getattr(s, "method", None) == "conservative" for s in steps):
            raise ValueError("conservative remapping requires location='cell'")
        self.src_dims = _spatial_dims(src)
        self.tgt_dims = _spatial_dims(tgt)
        self.src_shape = tuple(src.sizes[d] for d in self.src_dims)
        self.n_src = int(np.prod(self.src_shape))
        self.tgt_shape = tuple(tgt.sizes[d] for d in self.tgt_dims)
        self.tgt_coords = {"lon": tgt["lon"].variable, "lat": tgt["lat"].variable}
        self.unstructured = _is_unstructured(src)
        if post_mask_source and len(self.src_shape) != 2:
            raise ValueError(
                "post_mask_source needs a source grid with two horizontal dimensions"
            )
        raw, (inst, src_field, tgt_field, *_) = get_weights(
            src, tgt, build_stack(method), location, self.periodic
        )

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

        n_tgt = int(np.prod(self.tgt_shape))
        rows = np.repeat(
            raw.wgt_tgt_idx.astype(np.int64), raw.num_src_per_tgt.astype(np.int64)
        )
        matrix = sp.csr_matrix((raw.weights, (rows, used)), shape=(n_tgt, self.n_src))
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

    def __repr__(self):
        periodic = "n/a (unstructured grid)" if self.unstructured else self.periodic
        return (
            "yacpy Regridder\n"
            f"Regridding method:          {self.method}\n"
            f"Data location:              {self.location}\n"
            f"Input grid shape:           {self.src_shape}\n"
            f"Output grid shape:          {self.tgt_shape}\n"
            f"Periodic in longitude?      {periodic}"
        )

    def target_mask(self):
        """1 where a target point receives data, else 0, shaped like the target grid."""
        return xr.DataArray(
            (~self.fill_mask).astype(int).reshape(self.tgt_shape), dims=self.tgt_dims
        )

    def _apply(self, da):
        da = da.transpose(..., *self.src_dims)
        lead = da.shape[: da.ndim - len(self.src_dims)]
        dtype = da.dtype if np.issubdtype(da.dtype, np.floating) else np.float64
        out = da.values.reshape(-1, self.n_src) @ self.matrix.T
        out[:, self.fill_mask] = self.fill[self.fill_mask]
        return out.astype(dtype, copy=False).reshape(*lead, *self.tgt_shape)

    def _regrid_da(self, da, keep_attrs):
        dims = (*[d for d in da.dims if d not in self.src_dims], *self.tgt_dims)
        attrs = {**(da.attrs if keep_attrs else {}), "regrid_method": self.method}
        return xr.DataArray(self._apply(da), dims=dims, name=da.name, attrs=attrs)

    def _kept_coords(self, obj):
        # The grid definition of the source does not belong on the output.
        grid_vars = {"lon_b", "lat_b", "cell_vertices"}
        return {
            k: v
            for k, v in obj.coords.items()
            if k not in grid_vars and not set(v.dims) & set(self.src_dims)
        }

    def __call__(self, obj, keep_attrs=False):
        """Regrid a ``DataArray`` or ``Dataset``.

        The horizontal dimensions must be the last ones; other dimensions are kept.

        Parameters
        ----------
        obj : xarray.DataArray or xarray.Dataset
            Data on the source grid.
        keep_attrs : bool, default False
            Keep the attributes of the input.

        Returns
        -------
        xarray.DataArray or xarray.Dataset
            Data on the target grid, with the target ``lon`` and ``lat`` coordinates.
        """

        if isinstance(obj, xr.DataArray):
            out = self._regrid_da(obj, keep_attrs)
            return out.assign_coords({**self._kept_coords(obj), **self.tgt_coords})
        data = {
            name: self._regrid_da(da, keep_attrs)
            for name, da in obj.data_vars.items()
            if set(self.src_dims) <= set(da.dims)
        }
        out = xr.Dataset(data, coords={**self._kept_coords(obj), **self.tgt_coords})
        if keep_attrs:
            out.attrs.update(obj.attrs)
        return out
