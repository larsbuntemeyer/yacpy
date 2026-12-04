"""Regrid xarray Datasets with YAC weights applied via scipy."""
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


def _edges(centers, cyclic):
    half = np.diff(centers).mean() / 2
    if cyclic:
        return centers - half
    mid = (centers[1:] + centers[:-1]) / 2
    return np.concatenate([[centers[0] - half], mid, [centers[-1] + half]])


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

    def grid_points(name, ds):
        x = np.deg2rad(ds.lon.values)
        y = np.deg2rad(ds.lat.values)
        if location == "corner":
            grid = yac.Reg2dGrid(name, x, y, cyclic=[True, False])
            return grid, grid.def_points(yac.Location.CORNER, x, y)
        xe = _edges(x, True)
        ye = np.clip(_edges(y, False), -np.pi / 2, np.pi / 2)
        grid = yac.Reg2dGrid(name, xe, ye, cyclic=[True, False])
        return grid, grid.def_points(yac.Location.CELL, x, y)

    src_grid, src_pts = grid_points(src_name, src)
    tgt_grid, tgt_pts = grid_points(tgt_name, tgt)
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
    """Regrid ``lat``/``lon`` data from ``src`` to ``tgt`` grids.

    ``method`` is a ``yacpy.methods`` step, a sequence of steps, or a ``yac.InterpolationStack``.
    ``location`` is ``"corner"`` or ``"cell"``; conservative remapping requires ``"cell"``.
    """

    def __init__(self, src, tgt, method, location="corner"):
        if location not in ("corner", "cell"):
            raise ValueError(f"location must be 'corner' or 'cell', got {location!r}")
        if isinstance(method, yac.InterpolationStack):
            steps = []
        else:
            steps = [method] if isinstance(method, Step) else method
        if location != "cell" and any(getattr(s, "method", None) == "conservative" for s in steps):
            raise ValueError("conservative remapping requires location='cell'")
        self.n_src = src.lat.size * src.lon.size
        self.tgt_shape = (tgt.lat.size, tgt.lon.size)
        self.tgt_coords = {"lat": tgt.lat, "lon": tgt.lon}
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

        n_tgt = raw.src_indptr.size - 1
        self.matrix = sp.csr_matrix(
            (raw.weights, used, raw.src_indptr.astype(np.int64)),
            shape=(n_tgt, self.n_src))
        # Targets YAC filled with a constant instead of interpolating.
        self.fixed = np.full(n_tgt, np.nan)
        start = 0
        for value, count in zip(raw.fixed_values, raw.num_tgt_per_fixed_value):
            self.fixed[raw.tgt_idx_fixed[start:start + count].astype(np.int64)] = value
            start += int(count)

    def _apply(self, da):
        flat = da.transpose(..., "lat", "lon").values.reshape(-1, self.n_src)
        out = flat @ self.matrix.T
        mask = ~np.isnan(self.fixed)
        out[:, mask] = self.fixed[mask]
        return out.reshape(*da.shape[:-2], *self.tgt_shape)

    def __call__(self, ds):
        out = {}
        for name, da in ds.data_vars.items():
            dims = (*da.dims[:-2], "lat", "lon")
            out[name] = (dims, self._apply(da))
        coords = {**{k: v for k, v in ds.coords.items() if k not in ("lat", "lon")},
                  **self.tgt_coords}
        return xr.Dataset(out, coords=coords)
