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
        "senorge_temperature_daily_min",
        "senorge_temperature_daily_max",
        "senorge_precipitation_daily",
        "senorge_snow_depth_daily",
        "senorge_snow_water_equivalent_daily",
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
    for variable in ("tg", "tn", "tx", "rr"):
        assert SeNorgePlugin(variable=variable).variable == variable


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


def test_a_period_is_read_from_the_source_only_within_the_bbox_with_a_read_timeout(
    monkeypatch, tmp_path
):
    """THREDDS is asked for the extent only, a month at a time; a failed read is tried once more (CLIM-2103).

    Snow comes from its own file per variable, with lowercase dims and its rows south to north.
    """
    import asyncio
    import re
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import httpx
    import numpy as np
    import pytest
    import xarray as xr

    from senorge_geoservice_plugin.rasters import senorge

    # A coarse grid shaped like seNorge's (UTM 33, one chunk per day), larger than the bbox,
    # with seNorge's fill value in one cell.
    x = -100_000.0 + 10_000 * np.arange(60)
    y = 6_400_000.0 + 10_000 * np.arange(60)
    # Stamped 06:00, as seNorge's days are.
    time_ = np.array(["1996-03-01T06:00", "1996-03-02T06:00"], dtype="datetime64[ns]")
    raw = np.arange(2 * 60 * 60, dtype="float32").reshape(2, 60, 60)
    raw[0, 30, 30] = np.float32(-999.99)
    source = xr.Dataset({"tg": (("time", "Y", "X"), raw)}, coords={"time": time_, "Y": y, "X": x})
    encoding = {"tg": {"chunksizes": (1, 60, 60), "_FillValue": np.float32(-999.99)}}
    (tmp_path / "seNorge_2018" / "Archive").mkdir(parents=True)
    source.to_netcdf(tmp_path / "seNorge_2018" / "Archive" / "seNorge2018_1996.nc", encoding=encoding)
    snow = (raw[:, ::-1] / 100).astype("float32")  # rows south to north
    (tmp_path / "seNorge_snow" / "sd").mkdir(parents=True)
    xr.Dataset({"snow_depth": (("time", "y", "x"), snow)}, coords={"time": time_, "y": y[::-1], "x": x}).to_netcdf(
        tmp_path / "seNorge_snow" / "sd" / "sd_1996.nc"
    )
    monkeypatch.setattr(senorge, "_published", lambda url: True)

    requested = []
    requested_paths = []
    stall = threading.Event()
    cut_offs = [0]  # how many of the next responses to cut off

    class Thredds(BaseHTTPRequestHandler):
        """Answers a DAP2 request as THREDDS does: the DDS, a Data line, then XDR float32."""

        def log_message(self, *_):
            pass

        def do_GET(self):
            if stall.is_set():
                time.sleep(5)
                return
            ranges = re.findall(r"%5B(\d+):1:(\d+)%5D", self.path)
            key = tuple(slice(int(a), int(b) + 1) for a, b in ranges)
            requested.append(key)
            requested_paths.append(self.path)
            values = (snow if "/sd_" in self.path else raw)[key]
            body = b"Dataset {\n    Float32 tg;\n} seNorge;\nData:\n"
            body += np.array([values.size] * 2, ">i4").tobytes() + values.astype(">f4").tobytes()
            if cut_offs[0]:
                cut_offs[0] -= 1
                body = body[:-4]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Thredds)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # The file is opened from disk; the day's values are read from the server.
    monkeypatch.setattr(senorge, "THREDDS_BASE", str(tmp_path))
    monkeypatch.setattr(senorge, "READ_TIMEOUT", httpx.Timeout(1.0))
    monkeypatch.setattr(senorge, "READ_RETRY_PAUSE", 0)
    port = server.server_address[1]

    def plugin(until=None, variable="tg"):
        new = SeNorgePlugin(variable=variable)
        new._client.base_url = f"http://127.0.0.1:{port}"
        new._until = until  # as periods() sets it
        return new

    bbox = [5.14, 59.46, 10.95, 61.07]
    reader = plugin(until="1996-03-02")
    ds = asyncio.run(reader.fetch_period("1996-03-01", bbox))

    # The month's days to the range's end in one request, the next day taken from it.
    assert 0 < ds.sizes["y"] * ds.sizes["x"] < 60 * 60
    [(days, rows, columns)] = requested
    shape = (days.stop - days.start, rows.stop - rows.start, columns.stop - columns.start)
    assert shape == (2, ds.sizes["y"], ds.sizes["x"])
    expected = np.where(raw[0] == np.float32(-999.99), np.nan, raw[0])[rows, columns]
    np.testing.assert_array_equal(ds["tg"].values.ravel(), expected.ravel())
    second = asyncio.run(reader.fetch_period("1996-03-02", bbox))
    assert len(requested) == 1
    np.testing.assert_array_equal(second["tg"].values.ravel(), raw[1][rows, columns].ravel())
    # A range that ends sooner is read to its end only.
    asyncio.run(plugin(until="1996-03-01").fetch_period("1996-03-01", bbox))
    assert requested[-1][0] == slice(0, 1)

    depth = asyncio.run(plugin(variable="snow_depth").fetch_period("1996-03-01", bbox))
    # The same cells, compared by their coordinates (the store orders the rows), where tg has a value.
    got = depth["snow_depth"].sortby("y").values.squeeze()
    want = ds["tg"].sortby("y").values.squeeze() / 100
    np.testing.assert_allclose(got[~np.isnan(want)], want[~np.isnan(want)], rtol=1e-6)
    assert "/sd_1996.nc.dods" in requested_paths[-1]

    cut_offs[0] = 1
    asyncio.run(plugin().fetch_period("1996-03-02", bbox))
    assert len(requested) == 5
    cut_offs[0] = 2
    with pytest.raises(ValueError, match="cut off"):
        asyncio.run(plugin().fetch_period("1996-03-02", bbox))
    stall.set()
    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(plugin().fetch_period("1996-03-02", bbox))
    server.shutdown()


def test_kss_elevation_is_read_for_the_bbox_on_senorges_coordinates(monkeypatch, tmp_path):
    """The elevation grid is clipped to the bbox, with sea empty and seNorge's float coordinates."""
    import threading
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    import numpy as np
    import xarray as xr

    from senorge_geoservice_plugin.rasters import kss

    res = importlib.resources.files("senorge_geoservice_plugin") / "rasters" / "kss.yaml"
    [template] = yaml.safe_load(res.read_text(encoding="utf-8"))
    plugin = "senorge_geoservice_plugin.rasters.kss.KssElevationPlugin"
    assert template["ingestion"]["plugin"] == plugin

    # A coarse grid shaped like NVE's file: int32 Xc/Yc, north first, 1e20 over the sea.
    x = (-100_000 + 10_000 * np.arange(60)).astype("int32")
    y = (7_000_000 - 10_000 * np.arange(60)).astype("int32")
    orog = np.full((60, 60), 500.0, dtype="float32")
    orog[:, :5] = 1e20
    source = xr.Dataset({"orog": (("Yc", "Xc"), orog)}, coords={"Yc": y, "Xc": x})
    source["orog"].attrs = {"units": "m", "grid_mapping": "projection_utm"}
    source["projection_utm"] = xr.DataArray(0)
    source.to_netcdf(tmp_path / "norway_1km_orography.nc", encoding={"orog": {"_FillValue": 1e20}})

    def handler(*args, **kwargs):
        return SimpleHTTPRequestHandler(*args, directory=str(tmp_path), **kwargs)

    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    monkeypatch.setattr(kss, "ELEVATION_URL", f"http://127.0.0.1:{port}/norway_1km_orography.nc")
    ds = kss.KssElevationPlugin().fetch([4.0, 61.0, 8.0, 63.0])
    server.shutdown()

    assert 0 < ds.sizes["y"] * ds.sizes["x"] < 60 * 60
    assert ds.x.dtype == ds.y.dtype == np.float64
    assert set(np.asarray(ds.x.values)) <= set(x.astype("float64"))
    assert ds.rio.crs.to_epsg() == 32633
    values = ds["elevation"].values
    assert np.isnan(values).any() and set(np.unique(values[~np.isnan(values)])) == {500.0}
