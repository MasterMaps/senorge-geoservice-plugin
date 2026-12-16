import importlib.resources

import yaml

from senorge_geoservice_plugin.rasters.senorge import SeNorgePlugin

PLUGIN_PATH = "senorge_geoservice_plugin.rasters.senorge.SeNorgePlugin"


def _templates():
    res = importlib.resources.files("senorge_geoservice_plugin") / "rasters" / "senorge.yaml"
    return yaml.safe_load(res.read_text(encoding="utf-8"))


def test_templates_parse():
    templates = _templates()
    ids = {t["id"] for t in templates}
    assert ids == {
        "senorge_temperature_daily",
        "senorge_precipitation_daily",
        "senorge_temperature_daily_normal_1991_2020",
        "senorge_temperature_daily_anomaly_1991_2020",
    }
    # Source (ingestable) templates reference this plugin; derived ones are static.
    for t in templates:
        if t["sync"]["kind"] == "static":
            assert "ingestion" not in t
        else:
            assert t["ingestion"]["plugin"] == PLUGIN_PATH
            assert t["source_crs"] == "EPSG:32633"


def test_plugin_class_matches_template_crs():
    assert SeNorgePlugin.crs == 32633
    assert SeNorgePlugin(variable="tg") is not None


def test_periods_stop_at_the_newest_published_year_and_raise_when_thredds_is_down(monkeypatch):
    """A 404 is a year not published yet; a 502 is raised after one request, not ~70 (CLIM-2273)."""
    import asyncio
    from datetime import date

    import httpx
    import numpy as np
    import pytest
    import xarray as xr

    from senorge_geoservice_plugin.rasters import senorge

    year = date.today().year
    heads: list[str] = []
    down = False

    def head(url, **_):
        heads.append(url)
        status = 502 if down else (404 if f"_{year}.nc" in url else 200)
        return httpx.Response(status, request=httpx.Request("HEAD", url))

    def open_dataset(url, **_):
        assert f"_{year - 1}.nc" in url
        return xr.Dataset(coords={"time": np.array([f"{year - 1}-12-30T06:00"], dtype="datetime64[ns]")})

    monkeypatch.setattr(senorge.httpx, "head", head)
    monkeypatch.setattr(senorge.xr, "open_dataset", open_dataset)
    plugin = SeNorgePlugin(variable="tg")

    periods = asyncio.run(plugin.periods(f"{year - 1}-12-29", f"{year}-01-05"))
    assert periods == [f"{year - 1}-12-29", f"{year - 1}-12-30"]

    heads.clear()
    down = True
    with pytest.raises(httpx.HTTPStatusError, match="502"):
        asyncio.run(plugin.periods(f"{year - 1}-12-29", f"{year}-01-05"))
    assert len(heads) == 1


def test_a_period_is_read_from_the_source_only_within_the_bbox(monkeypatch, tmp_path):
    """THREDDS is asked for the extent, not every day of all Norway (CLIM-2103)."""
    import asyncio

    import numpy as np
    import xarray as xr
    from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

    from senorge_geoservice_plugin.rasters import senorge

    # A coarse grid shaped like seNorge's (UTM 33, one chunk per day), larger than the bbox.
    x = -100_000.0 + 10_000 * np.arange(60)
    y = 6_400_000.0 + 10_000 * np.arange(60)
    time = np.array(["1996-03-01", "1996-03-02"], dtype="datetime64[ns]")
    tg = (("time", "Y", "X"), np.ones((2, 60, 60), "float32"))
    source = xr.Dataset({"tg": tg}, coords={"time": time, "Y": y, "X": x})
    source.to_netcdf(tmp_path / "seNorge2018_1996.nc", encoding={"tg": {"chunksizes": (1, 60, 60)}})
    monkeypatch.setattr(senorge, "THREDDS_BASE", str(tmp_path))
    monkeypatch.setattr(senorge, "_published", lambda url: True)

    requested = []
    getitem = NetCDF4ArrayWrapper._getitem

    def record(self, key):
        if self.variable_name == "tg":
            requested.append(key)
        return getitem(self, key)

    monkeypatch.setattr(NetCDF4ArrayWrapper, "_getitem", record)
    plugin = SeNorgePlugin(variable="tg")
    ds = asyncio.run(plugin.fetch_period("1996-03-01", [5.14, 59.46, 10.95, 61.07]))

    assert 0 < ds.sizes["y"] * ds.sizes["x"] < 60 * 60
    [(days, rows, columns)] = requested
    shape = (days.stop - days.start, rows.stop - rows.start, columns.stop - columns.start)
    assert shape == (1, ds.sizes["y"], ds.sizes["x"])
