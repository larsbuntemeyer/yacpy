import numpy as np
import pytest
import xarray as xr

import yacpy


def test_regular_nearest_neighbor_preserves_source_values():
    src = yacpy.make_ds(72, 37)
    tgt = yacpy.make_ds(36, 19)

    out = yacpy.Regridder(src, tgt, yacpy.nnn())(src)

    assert out.f.shape == tgt.f.shape
    assert np.isfinite(out.f.values).all()
    assert np.isin(out.f.values.round(12), src.f.values.round(12)).all()


def test_fixed_stack_fills_targets_outside_source():
    src = xr.Dataset(
        {"t": (("lat", "lon"), np.arange(15, dtype=float).reshape(3, 5))},
        coords={"lat": [-30.0, 0.0, 30.0], "lon": [0.0, 5.0, 10.0, 15.0, 20.0]},
    )
    tgt = xr.Dataset(coords={"lat": [-40.0, -20.0, 20.0, 40.0], "lon": [-5.0, 5.0, 15.0, 25.0]})

    out = yacpy.Regridder(src, tgt, [yacpy.average("AVG_BARY"), yacpy.fixed(-1.0)])(src.t)

    assert np.isfinite(out.values).all()
    assert (out.values == -1.0).any()
    assert out.dims == ("lat", "lon")


def test_unstructured_vertex_grid_regrids_to_rectilinear_grid():
    lon = np.array([0.0, 20.0, 20.0, 0.0])
    lat = np.array([0.0, 0.0, 20.0, 20.0])
    connectivity = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    src = xr.Dataset(
        {"t": ("vertex", np.sin(np.deg2rad(lat)) + np.cos(np.deg2rad(lon)))},
        coords={
            "lon": ("vertex", lon),
            "lat": ("vertex", lat),
            "cell_vertices": (("cell", "nv"), connectivity),
        },
    )
    tgt = xr.Dataset(coords={"lon": [5.0, 10.0, 15.0], "lat": [5.0, 10.0, 15.0]})

    out = yacpy.Regridder(src, tgt, yacpy.average("AVG_BARY"))(src.t)

    assert out.dims == ("lat", "lon")
    assert out.shape == (3, 3)
    assert np.isfinite(out.values).all()


def test_target_mask_excludes_points_and_is_reported():
    src = xr.Dataset(
        {"t": (("lat", "lon"), np.arange(9, dtype=float).reshape(3, 3))},
        coords={"lat": [0.0, 1.0, 2.0], "lon": [0.0, 1.0, 2.0]},
    )
    tgt = xr.Dataset(
        coords={"lat": [0.0, 1.0], "lon": [0.0, 1.0]},
        data_vars={"mask": (("lat", "lon"), [[0, 1], [1, 1]])},
    )

    regridder = yacpy.Regridder(src, tgt, yacpy.nnn())
    out = regridder(src.t)

    np.testing.assert_array_equal(regridder.target_mask().values, [[0, 1], [1, 1]])
    assert np.isnan(out.values[0, 0])
    assert out.values[0, 1] == src.t.values[0, 1]


def test_source_mask_and_domain_edge_mask_are_applied():
    values = np.arange(9, dtype=float).reshape(3, 3)
    src = xr.Dataset(
        {
            "t": (("lat", "lon"), values),
            "mask": (("lat", "lon"), [[1, 1, 1], [1, 0, 1], [1, 1, 1]]),
        },
        coords={"lat": [0.0, 1.0, 2.0], "lon": [0.0, 1.0, 2.0]},
    )
    tgt = xr.Dataset(coords={"lat": [0.0, 1.0, 2.0], "lon": [0.0, 1.0, 2.0]})

    masked_source = yacpy.Regridder(src, tgt, yacpy.nnn())(src.t)
    with pytest.warns(
        FutureWarning, match="post_mask_source='domain_edge' is deprecated"
    ):
        domain_edge = yacpy.Regridder(
            src.drop_vars("mask"),
            tgt,
            yacpy.nnn(),
            post_mask_source="domain_edge",
        )(src.t)

    assert masked_source.values[1, 1] != values[1, 1]
    np.testing.assert_array_equal(domain_edge.values, np.full((3, 3), values[1, 1]))
