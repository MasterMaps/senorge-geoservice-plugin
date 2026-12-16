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


def test_a_period_is_read_from_the_source_only_within_the_bbox_with_a_read_timeout(
    monkeypatch, tmp_path
):
    """THREDDS is asked for the extent only; a failed read is tried once more (CLIM-2103)."""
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
    time_ = np.array(["1996-03-01", "1996-03-02"], dtype="datetime64[ns]")
    raw = np.arange(2 * 60 * 60, dtype="float32").reshape(2, 60, 60)
    raw[0, 30, 30] = np.float32(-999.99)
    source = xr.Dataset({"tg": (("time", "Y", "X"), raw)}, coords={"time": time_, "Y": y, "X": x})
    encoding = {"tg": {"chunksizes": (1, 60, 60), "_FillValue": np.float32(-999.99)}}
    source.to_netcdf(tmp_path / "seNorge2018_1996.nc", encoding=encoding)
    monkeypatch.setattr(senorge, "_published", lambda url: True)

    requested = []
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
            values = raw[key]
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
    plugin = SeNorgePlugin(variable="tg")
    plugin._client.base_url = f"http://127.0.0.1:{server.server_address[1]}"
    bbox = [5.14, 59.46, 10.95, 61.07]
    ds = asyncio.run(plugin.fetch_period("1996-03-01", bbox))

    assert 0 < ds.sizes["y"] * ds.sizes["x"] < 60 * 60
    [(days, rows, columns)] = requested
    shape = (days.stop - days.start, rows.stop - rows.start, columns.stop - columns.start)
    assert shape == (1, ds.sizes["y"], ds.sizes["x"])
    expected = np.where(raw[0] == np.float32(-999.99), np.nan, raw[0])[rows, columns]
    np.testing.assert_array_equal(ds["tg"].values.ravel(), expected.ravel())

    cut_offs[0] = 1
    asyncio.run(plugin.fetch_period("1996-03-02", bbox))
    assert len(requested) == 3
    cut_offs[0] = 2
    with pytest.raises(ValueError, match="cut off"):
        asyncio.run(plugin.fetch_period("1996-03-02", bbox))
    stall.set()
    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(plugin.fetch_period("1996-03-02", bbox))
    server.shutdown()
