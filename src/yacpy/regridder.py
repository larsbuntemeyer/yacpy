"""Regrid xarray Datasets and DataArrays with YAC Core interpolation objects."""

import numpy as np
import xarray as xr

from ._core import (
    _is_unstructured,
    _resolve_periodic,
    compute_weights as _compute_weights,
)
from .methods import Step, build_stack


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


def get_weights(
    src, tgt, stack, location="corner", periodic=None, post_mask_source=None
):
    """Build YAC Core grids and compute reusable interpolation weights.

    Low-level helper behind `Regridder`. It does not create YAC components or a coupling.

    Parameters
    ----------
    src, tgt : xarray.Dataset
        Source and target grids with ``lon`` and ``lat`` coordinates in degrees, as for
        `Regridder`.
    stack : yac.core.InterpolationStack or sequence of yacpy method Steps
        The interpolation method or ordered fallback stack, see `yacpy.build_stack`.
    location : {"corner", "cell"}, default "corner"
        Whether the data live on the grid points (``"corner"``) or at cell centres (``"cell"``).
    periodic : bool, optional
        Whether the 1D source grid wraps around in longitude. By default it is detected from
        the longitudes.

    Returns
    -------
    weights : yac.core.InterpWeights
        Reusable YAC Core interpolation weights.
    keep_alive : tuple
        The YAC Core stack, grids, fields, and Core module backing the weights. Keep them alive
        for as long as the returned weights are used.
    """

    return _compute_weights(src, tgt, stack, location, periodic, post_mask_source)


class Regridder:
    """Regrid data from one grid to another, with weights computed by YAC.

    Works like `xesmf.Regridder`: build the regridder once from the two grids, then call it on
    a `xarray.Dataset` or `xarray.DataArray` as often as needed. YAC Core computes and stores
    the interpolation weights; its interpolation object applies them to each input array.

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
    method : yacpy.methods.Step, sequence of Step, or yac.core.InterpolationStack
        The interpolation method, for example ``yacpy.nnn()`` or ``yacpy.conservative()``. A
        sequence is tried in order, and later steps fill the targets earlier steps cannot,
        for example ``[yacpy.average(), yacpy.creep()]``. To customize a stack, pass a
        ``yac.core.InterpolationStack``.
    location : {"corner", "cell"}, default "corner"
        Where the data live: on the grid points (``"corner"``, what xESMF does for bilinear and
        nearest-neighbour) or at the cell centres (``"cell"``, what xESMF does for
        conservative). ``conservative`` requires ``"cell"``.
    post_mask_source : {None, "domain_edge"}, default None
        Deprecated. ``"domain_edge"`` masks the outermost source points before computing
        weights; it does not remove weights afterward and may not prevent extrapolation with
        unbounded nearest-neighbour methods. Use a distance-limited method such as
        ``dnn(search_distance_type="FIXED", search_distance=...)`` instead.
    periodic : bool, optional
        Whether the 1D source grid wraps around in longitude, like ``periodic`` in xESMF. By
        default this is detected: a grid is periodic if its longitudes cover the full circle.
        2D grids are never periodic.

    Attributes
    ----------
    weights : yac.core.InterpWeights
        YAC Core interpolation weights reusable across data arrays.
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

    YAC Core initializes MPI and YAxt when first imported. It should not be mixed with YAC's
    higher-level MCI interface in the same process. Direct YAC Core stacks are supported;
    ``yac.InterpolationStack`` instances from MCI are not.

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
        steps = [method] if isinstance(method, Step) else method
        if isinstance(steps, (list, tuple)):
            if location != "cell" and any(
                getattr(step, "method", None) == "conservative" for step in steps
            ):
                raise ValueError("conservative remapping requires location='cell'")
            self.method = "+".join(step.method for step in steps)
        else:
            self.method = "custom interpolation stack"
        self.location = location
        self.periodic = _resolve_periodic(src, periodic)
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
        self.weights, self._keep_alive = get_weights(
            src, tgt, build_stack(method), location, self.periodic, post_mask_source
        )
        self._interpolations = {}
        probe = self._apply_values(np.ones((1, self.n_src), dtype=np.float64))
        self.fill_mask = ~np.isfinite(probe[0])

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

    def _get_interpolation(self, collection_size):
        interpolation = self._interpolations.get(collection_size)
        if interpolation is None:
            interpolation = self.weights.get_interpolation(
                collection_size=collection_size
            )
            self._interpolations[collection_size] = interpolation
        return interpolation

    def _apply_values(self, values):
        values = np.ascontiguousarray(values, dtype=np.float64)
        result = np.full(
            (values.shape[0], int(np.prod(self.tgt_shape))), np.nan, dtype=np.float64
        )
        self._get_interpolation(values.shape[0])(values, tgt=result)
        return result

    def _apply(self, da):
        da = da.transpose(..., *self.src_dims)
        lead = da.shape[: da.ndim - len(self.src_dims)]
        dtype = da.dtype if np.issubdtype(da.dtype, np.floating) else np.float64
        out = self._apply_values(da.values.reshape(-1, self.n_src))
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
