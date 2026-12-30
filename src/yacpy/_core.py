"""YAC Core grid construction and weight generation for xarray grids."""
import importlib
import warnings

import numpy as np
import xarray as xr

from .methods import Step


def _get_core():
    """Import YAC Core after loading the matching MPI runtime through mpi4py.

    In the tested MPICH environment, importing ``yac.core`` without first importing
    ``mpi4py.MPI`` caused an MPI finalization error at process shutdown. This ordering
    avoids that error.
    """

    try:
        importlib.import_module("mpi4py.MPI")
    except ImportError as exc:
        raise ImportError(
            "The YAC Core Python bindings must provide mpi4py built against the same MPI as YAC."
        ) from exc
    return importlib.import_module("yac.core")


def _core_location(core, location):
    return {
        "corner": core.yac_location.YAC_LOC_CORNER,
        "cell": core.yac_location.YAC_LOC_CELL,
    }[location]


def _is_unstructured(ds):
    lon, lat = ds["lon"], ds["lat"]
    return lon.ndim == 1 and lat.ndim == 1 and lon.dims == lat.dims


def _enum(core_type, value):
    if value is None or isinstance(value, core_type):
        return value
    name = getattr(value, "name", str(value)).upper()
    names = [item for item in dir(core_type) if item.isupper()]
    for item in names:
        if item == name or item.endswith(f"_{name}"):
            return getattr(core_type, item)
    raise ValueError(f"Unsupported YAC enum value: {value!r}")


def _core_step(stack, step, core=None):
    core = core or _get_core()
    names = {
        "average": ("weight_type", "partial_coverage"),
        "conservative": ("order", "enforced_conserv", "partial_coverage", "normalisation"),
        "nnn": ("nnn_type", "n", "max_search_distance", "scale"),
        "dnn": ("weight_type", "search_distance_type", "search_distance", "scale"),
        "ncc": ("weight_type", "partial_coverage"),
        "rbf": ("n", "max_search_distance", "scale"),
        "spmap": ("spread_distance", "max_search_distance", "weight_type", "scale_type",
                  "src_sphere_radius", "src_filename", "src_varname", "src_min_global_id",
                  "tgt_sphere_radius", "tgt_filename", "tgt_varname", "tgt_min_global_id"),
        "creep": ("creep_distance",),
        "fixed": ("value",),
        "check": ("constructor_key", "do_search_key"),
        "user_file": ("filename", "on_missing_file", "on_success"),
    }
    if step.method not in names and step.method != "hcsbb":
        raise ValueError(f"Unsupported interpolation method: {step.method!r}")
    if step.method == "hcsbb":
        if step.args or step.kwargs:
            raise TypeError("yac.core HCSBB does not expose method options")
        stack.add_bernstein_bezier()
        return

    parameters = dict(step.kwargs)
    for key, value in zip(names[step.method], step.args):
        if key in parameters:
            raise TypeError(f"{step.method} got multiple values for {key!r}")
        parameters[key] = value

    aliases = {
        "average": {"reduction_type": "weight_type"},
        "nnn": {"reduction_type": "nnn_type", "weight_type": "nnn_type"},
        "dnn": {"reduction_type": "weight_type"},
        "ncc": {"reduction_type": "weight_type"},
    }
    for old, new in aliases.get(step.method, {}).items():
        if old in parameters:
            if new in parameters:
                raise TypeError(f"{step.method} got both {old!r} and {new!r}")
            parameters[new] = parameters.pop(old)

    if step.method == "spmap":
        parameters.setdefault("src_sphere_radius", 1.0)
        parameters.setdefault("tgt_sphere_radius", 1.0)

    enum_types = {
        "average": {"weight_type": core.yac_interp_avg_weight_type},
        "conservative": {"normalisation": core.yac_interp_method_conserv_normalisation},
        "nnn": {"nnn_type": core.yac_interp_nnn_weight_type},
        "dnn": {
            "weight_type": core.yac_interp_dnn_weight_type,
            "search_distance_type": core.yac_interp_dnn_search_distance_type,
        },
        "ncc": {"weight_type": core.yac_interp_ncc_weight_type},
        "spmap": {
            "weight_type": core.yac_interp_spmap_weight_type,
            "scale_type": core.yac_interp_spmap_scale_type,
        },
        "user_file": {
            "on_missing_file": core.yac_interp_file_on_missing_file,
            "on_success": core.yac_interp_file_on_success,
        },
    }
    for key, enum_type in enum_types.get(step.method, {}).items():
        if key in parameters:
            parameters[key] = _enum(enum_type, parameters[key])

    if step.method == "spmap":
        step_method = "source_to_target_map"
    else:
        step_method = step.method
    if step_method == "hcsbb":
        step_method = "bernstein_bezier"
    getattr(stack, f"add_{step_method}")(**parameters)


def build_core_stack(method, core=None):
    core = core or _get_core()
    if isinstance(method, core.InterpolationStack):
        return method
    if method.__class__.__name__ == "InterpolationStack" and method.__class__.__module__.startswith("yac"):
        raise TypeError(
            "MCI yac.InterpolationStack cannot be used with YAC Core. Pass yacpy method steps "
            "or a yac.core.InterpolationStack instead."
        )
    steps = [method] if isinstance(method, Step) else list(method)
    stack = core.InterpolationStack()
    for step in steps:
        if not isinstance(step, Step):
            raise TypeError("method must be a yacpy Step, a sequence of Steps, or a YAC Core stack")
        _core_step(stack, step, core)
    return stack


def _valid_connectivity(ds):
    connectivity = np.asarray(ds["cell_vertices"].values)
    if connectivity.ndim != 2:
        raise ValueError("'cell_vertices' must have dimensions (cell, vertices per cell)")
    if (connectivity < -1).any():
        raise ValueError("cell_vertices may use -1 only to pad cells with fewer vertices")
    valid = connectivity >= 0
    counts = valid.sum(axis=1)
    if (counts < 3).any():
        raise ValueError("Each unstructured cell needs at least three vertices")
    return counts.astype(np.intc), connectivity[valid].astype(np.intc)


def _quad_connectivity(shape):
    ny, nx = shape
    indices = np.arange(ny * nx, dtype=np.intc).reshape(ny, nx)
    return np.stack(
        [indices[:-1, :-1], indices[:-1, 1:], indices[1:, 1:], indices[1:, :-1]],
        axis=-1,
    ).reshape(-1, 4)


def _grid_and_field(core, name, ds, location, periodic=None, post_mask_source=None):
    location_id = _core_location(core, location)
    unstructured = ds["lon"].ndim == 1 and ds["lat"].ndim == 1 and ds["lon"].dims == ds["lat"].dims
    lon = np.asarray(ds["lon"].values, dtype=np.float64)
    lat = np.asarray(ds["lat"].values, dtype=np.float64)

    if unstructured:
        if "cell_vertices" not in ds:
            raise ValueError("unstructured grids need a 'cell_vertices' variable")
        counts, connectivity = _valid_connectivity(ds)
        if location == "corner":
            vertex_lon, vertex_lat = lon, lat
        else:
            if "lon_b" not in ds or "lat_b" not in ds:
                raise ValueError("location='cell' on unstructured grids needs lon_b/lat_b vertices")
            if lon.size != counts.size:
                raise ValueError("location='cell' needs one lon/lat point per cell")
            vertex_lon = np.asarray(ds["lon_b"].values, dtype=np.float64)
            vertex_lat = np.asarray(ds["lat_b"].values, dtype=np.float64)
        grid = core.BasicGrid.unstruct_new(
            name, counts, np.deg2rad(vertex_lon), np.deg2rad(vertex_lat), connectivity
        )
        point_lon, point_lat = np.deg2rad(lon), np.deg2rad(lat)
    elif lon.ndim == 1 and lat.ndim == 1:
        periodic = _resolve_periodic(ds, periodic)
        lon_rad, lat_rad = np.deg2rad(lon), np.deg2rad(lat)
        if location == "corner":
            lon_vertices, lat_vertices = lon_rad, lat_rad
            point_lon, point_lat = np.meshgrid(lon_rad, lat_rad)
        elif "lon_b" in ds and "lat_b" in ds:
            lon_vertices = np.asarray(ds["lon_b"].values, dtype=np.float64)
            lat_vertices = np.asarray(ds["lat_b"].values, dtype=np.float64)
            if lon_vertices.ndim != 1 or lat_vertices.ndim != 1:
                raise ValueError("rectilinear lon_b and lat_b must be 1D")
            lon_vertices, lat_vertices = np.deg2rad(lon_vertices), np.deg2rad(lat_vertices)
            point_lon, point_lat = np.meshgrid(lon_rad, lat_rad)
            periodic = False
        else:
            lon_vertices = np.deg2rad(_edges(lon, periodic))
            lat_vertices = np.clip(np.deg2rad(_edges(lat, False)), -np.pi / 2, np.pi / 2)
            point_lon, point_lat = np.meshgrid(lon_rad, lat_rad)
        grid = core.BasicGrid.reg_2d_new(
            name, lon_vertices, lat_vertices, cyclic=[periodic, False]
        )
    elif lon.ndim == 2 and lat.ndim == 2 and lon.shape == lat.shape:
        if location == "corner":
            vertex_lon, vertex_lat = lon, lat
            point_lon, point_lat = lon, lat
        else:
            if "lon_b" not in ds or "lat_b" not in ds:
                raise ValueError("location='cell' on curvilinear grids needs lon_b/lat_b vertices")
            vertex_lon = np.asarray(ds["lon_b"].values, dtype=np.float64)
            vertex_lat = np.asarray(ds["lat_b"].values, dtype=np.float64)
            if vertex_lon.shape != vertex_lat.shape:
                raise ValueError("lon_b and lat_b must have the same shape")
            point_lon, point_lat = lon, lat
        connectivity = _quad_connectivity(vertex_lon.shape)
        grid = core.BasicGrid.unstruct_new(
            name,
            np.full(connectivity.shape[0], connectivity.shape[1], dtype=np.intc),
            np.deg2rad(vertex_lon).ravel(),
            np.deg2rad(vertex_lat).ravel(),
            connectivity.ravel(),
        )
        point_lon, point_lat = np.deg2rad(point_lon).ravel(), np.deg2rad(point_lat).ravel()
    else:
        raise ValueError("lon/lat must be 1D rectilinear, 1D unstructured, or matching 2D curvilinear arrays")

    coordinates = grid.add_coordinates(
        location_id, np.asarray(point_lon).ravel(), np.asarray(point_lat).ravel()
    )
    mask = None
    if "mask" in ds:
        mask_values = np.asarray(ds["mask"].values).ravel() != 0
        mask = grid.add_mask(location_id, mask_values)
    if post_mask_source == "domain_edge":
        if unstructured:
            raise ValueError("post_mask_source='domain_edge' is not defined for unstructured grids")
        if lon.ndim != 1 and lon.ndim != 2:
            raise ValueError("post_mask_source='domain_edge' needs a structured source grid")
        edge_mask = np.ones(point_lon.size, dtype=bool)
        shape = (lat.size, lon.size) if lon.ndim == 1 else lon.shape
        edge_mask = edge_mask.reshape(shape)
        edge_mask[[0, -1], :] = False
        edge_mask[:, [0, -1]] = False
        edge_mask = edge_mask.ravel()
        if mask is not None:
            mask_values &= edge_mask
            mask = grid.add_mask(location_id, mask_values)
        else:
            mask = grid.add_mask(location_id, edge_mask)
    field = core.InterpField(coordinates, mask=mask)
    return grid, field


def compute_weights(src, tgt, method, location="corner", periodic=None, post_mask_source=None):
    """Construct YAC Core grids and compute an in-memory interpolation object."""
    if post_mask_source == "domain_edge":
        warnings.warn(
            "post_mask_source='domain_edge' is deprecated and will be removed in a future release. "
            "It masks edge source locations before weight computation and does not prevent "
            "extrapolation by unbounded nearest-neighbour methods. Use a distance-limited method "
            "such as dnn(search_distance_type='FIXED', search_distance=...) instead.",
            FutureWarning,
            stacklevel=3,
        )
    core = _get_core()
    stack = build_core_stack(method, core)
    src_grid, src_field = _grid_and_field(core, "yacpy_source", src, location, periodic, post_mask_source)
    tgt_grid, tgt_field = _grid_and_field(core, "yacpy_target", tgt, location)
    weights = core.compute_weights(stack, src_field, tgt_field)
    return weights, (core, stack, src_grid, tgt_grid, src_field, tgt_field)


def _resolve_periodic(ds, periodic):
    if periodic is not None:
        return bool(periodic)
    lon = ds["lon"]
    if lon.ndim != 1 or lon.dims == ds["lat"].dims:
        return False
    values = np.asarray(lon.values, dtype=float)
    if values.size < 2:
        return False
    step = abs(np.diff(values).mean())
    return bool(abs(abs(values[-1] - values[0]) + step - 360.0) < 0.1 * step)


def _edges(centers, cyclic):
    half = np.diff(centers).mean() / 2
    if cyclic:
        return centers - half
    mid = (centers[1:] + centers[:-1]) / 2
    return np.concatenate([[centers[0] - half], mid, [centers[-1] + half]])
