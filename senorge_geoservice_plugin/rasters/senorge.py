"""SeNorge daily climate and snow data — BaseDatasetPlugin.

Downloads gridded daily temperature (tg, tn, tx) and precipitation (rr) of seNorge 2018, and
snow depth and snow water equivalent of seNorge's snow model, from the Norwegian
Meteorological Institute's THREDDS OPeNDAP service.

Sources: https://thredds.met.no/thredds/catalog/senorge/seNorge_2018/Archive/ (one file a year
with every variable) and https://thredds.met.no/thredds/catalog/senorge/seNorge_snow/ (a folder
per variable, one file a year), on the same 1 km cells.
Coverage: Norway only, daily from 1957-01-01 (snow from 1958).
Native resolution: 1 km x 1 km on UTM33 grid (EPSG:32633).

THREDDS serves annual NetCDF files over OPeNDAP.  One plugin period is one
calendar day; the annual file is opened once per year and cached on the plugin
instance. Values are requested for the bbox only, a month at a time: from the
day asked for to the end of its month or of the requested range, in one request,
and the following days are taken from it. MET Norway asks for fewer, larger
requests to its THREDDS server, and a backfill of decades would otherwise send one
request per day.
Timestamps are at 06:00 UTC (seNorge convention for meteorological days), midnight for snow.

The sources use X/Y dims (lowercase for snow, whose rows also run south to north), a
``time`` dim, and 2D auxiliary longitude/latitude coordinates; ``normalize_period`` handles
all of that —
dropping the 2D helpers, renaming to the canonical x/y/t, and reprojecting the
WGS84 bbox onto the UTM33 grid for the spatial clip.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date
from typing import Any, NamedTuple

import httpx
import netCDF4
import numpy as np
import xarray as xr

from open_geo_service.streaming import BaseDatasetPlugin, daily_period_ids, normalize_period

logger = logging.getLogger(__name__)

THREDDS_BASE = "https://thredds.met.no/thredds/dodsC/senorge"

# SeNorge data starts in 1957; earlier years do not exist.
DATA_START_YEAR = 1957


class _Source(NamedTuple):
    """Where a variable's yearly files are, below THREDDS_BASE, and how they name it and their dims."""

    path: str  # with {year}
    name: str
    y: str
    x: str


_ARCHIVE = "seNorge_2018/Archive/seNorge2018_{year}.nc"
_VARIABLES = {
    **{variable: _Source(_ARCHIVE, variable, "Y", "X") for variable in ("tg", "tn", "tx", "rr")},
    "snow_depth": _Source("seNorge_snow/sd/sd_{year}.nc", "snow_depth", "y", "x"),
    "snow_water_equivalent": _Source("seNorge_snow/swe/swe_{year}.nc", "snow_water_equivalent", "y", "x"),
}

# THREDDS can stall mid-request without closing the connection. The netCDF library and pydap
# apply no timeout to a data read, so a day's values are requested here with one.
READ_TIMEOUT = httpx.Timeout(120.0, connect=30.0)
# THREDDS now and then fails one request (no answer, a response cut off or without values), so
# a failed read is tried once more after this pause. If that fails too, the period fails, and the
# next run resumes after the last committed batch.
READ_RETRY_PAUSE = 30.0
# The netCDF library honours this for opening a file (its structure and coordinates) only.
netCDF4.rc_set("HTTP.TIMEOUT", "120")


class SeNorgePlugin(BaseDatasetPlugin):
    """BaseDatasetPlugin for seNorge daily temperature, precipitation and snow.

    Each period is one calendar day (YYYY-MM-DD).  The annual NetCDF file for
    a given year is opened once and cached on the instance, and its values are read a
    month at a time (see the module docstring).

    No ``probe`` is declared: the orchestrator infers the grid (shape, dtype,
    and nodata from the source ``_FillValue``) from the first fetched period.
    The CRS alone cannot be inferred once the data is normalised, so it is
    declared via the ``crs`` class attribute — which also drives the bbox
    reprojection in ``normalize_period``.

    Args:
        variable: seNorge variable name — 'tg', 'tn' or 'tx' (the day's mean, lowest
            and highest temperature, °C), 'rr' (daily precipitation, mm), 'snow_depth' (cm)
            or 'snow_water_equivalent' (mm).
    """

    max_concurrency = 1
    commit_batch_size = 30
    crs = 32633

    def __init__(self, variable: str, **_: Any) -> None:
        if variable not in _VARIABLES:
            raise ValueError(f"variable must be one of {', '.join(_VARIABLES)}, got {variable!r}")
        self.variable = variable
        self._source = _VARIABLES[variable]
        self._cache_year: int | None = None
        self._cache_ds: xr.Dataset | None = None
        # The last day of the range asked for, so a read stops there rather than at the month's end.
        self._until: str | None = None
        # The days read last: the year, the area's rows and columns, the time index of the
        # first day, and their values.
        self._block: tuple[int, slice, slice, int, np.ndarray] | None = None
        # One connection for every day's read, as the netCDF library keeps one.
        self._client = httpx.Client(timeout=READ_TIMEOUT, follow_redirects=True)

    def _url(self, year: int) -> str:
        """The OPeNDAP address of the variable's file for ``year``."""
        return f"{THREDDS_BASE}/{self._source.path.format(year=year)}"

    async def periods(self, start: str, end: str) -> list[str]:
        """Return daily period IDs within seNorge availability (1957-01-01 .. latest published).

        The end is capped at the latest published day (``_latest_available``), so the
        engine never enumerates days the archive hasn't released yet — which would make
        ``fetch_period`` open absent timesteps and either error or stall mid-ingest.
        """
        clamped_start = max(start[:10], f"{DATA_START_YEAR}-01-01")
        self._until = end[:10]
        cutoff = await asyncio.to_thread(self._latest_available)
        return daily_period_ids(clamped_start, end[:10], cutoff=cutoff)

    def _latest_available(self) -> str:
        """Latest published seNorge day = last timestep of the most recent annual file.

        seNorge_2018 lags real time and the current-year file is filled incrementally, so
        probe the annual files newest-first and read the last ``time`` value of the first
        one that is published. Falls back to the data start if none is.

        A file THREDDS answers 404 for is not published yet. Any other failure, THREDDS down
        or answering 502, is raised after one request, rather than probing every year back to
        1957: Open Geo Service tells the caller the source could not be reached.
        """
        for year in range(date.today().year, DATA_START_YEAR - 1, -1):
            url = self._url(year)
            if not _published(url):
                continue
            ds = xr.open_dataset(url, engine="netcdf4")
            try:
                last = ds["time"].values[-1]
            finally:
                ds.close()
            return str(np.datetime_as_string(np.datetime64(last), unit="D"))
        return f"{DATA_START_YEAR}-01-01"

    async def fetch_period(self, period_id: str, bbox: list[float], **_: Any) -> xr.Dataset:
        """Fetch one day from the annual THREDDS OPeNDAP file, clipped to bbox."""
        import rioxarray  # noqa: F401  # activates the .rio accessor for write_crs

        year = int(period_id[:4])
        if self._cache_year != year:
            url = self._url(year)
            logger.info("Opening seNorge annual file for %d: %s", year, url)
            # The netCDF library reports THREDDS down as a bare I/O error; this says so first.
            if not _published(url):
                raise FileNotFoundError(f"seNorge has no file for {year} at {url}")
            # Without dask chunks: the values are requested by _read_month, for the bbox only.
            self._cache_ds = xr.open_dataset(url, engine="netcdf4")
            self._cache_year = year
        assert self._cache_ds is not None

        day = period_id[:10]
        logger.info("Fetching seNorge %s", day)
        source = self._cache_ds[[self.variable]].sel(time=slice(day, day)).rio.write_crs(self.crs)
        # The clip, run without loading, names the rows and columns to request.
        clipped = normalize_period(source, variable=self.variable, bbox=bbox)
        rows = _positions(source[self._source.y].values, clipped["y"].values)
        columns = _positions(source[self._source.x].values, clipped["x"].values)
        times = self._cache_ds["time"].values
        time_index = int(np.flatnonzero(times == source["time"].values[0])[0])
        block = self._block
        if block is None or block[:3] != (year, rows, columns) or not 0 <= time_index - block[3] < len(block[4]):
            values = await self._read_month(year, times, time_index, rows, columns)
            block = self._block = (year, rows, columns, time_index, values)
        offset = time_index - block[3]
        values = block[4][offset : offset + 1].copy()
        fill = self._cache_ds[self.variable].encoding.get("_FillValue")
        if fill is not None:
            values[values == np.float32(fill)] = np.nan
        part = source.isel({self._source.y: rows, self._source.x: columns})
        part[self.variable] = part[self.variable].copy(data=values)
        return normalize_period(part, variable=self.variable, bbox=bbox).load()

    async def _read_month(self, year: int, times: np.ndarray, first: int, rows: slice, columns: slice) -> np.ndarray:
        """The values from day ``first`` to the end of its month or of the range asked for, in one request."""
        month = times[first].astype("datetime64[M]")
        last = int(np.flatnonzero(times.astype("datetime64[M]") == month)[-1])
        if self._until is not None:
            # By day: seNorge's days are stamped 06:00, after the midnight of a bare date.
            days = times.astype("datetime64[D]")
            last = min(last, max(first, int(np.searchsorted(days, np.datetime64(self._until, "D"), side="right")) - 1))
        url = self._url(year)
        logger.info("Reading seNorge %s, %d days", str(times[first])[:10], last - first + 1)
        read = (_read_days, self._client, url, self._source.name, slice(first, last + 1), rows, columns)
        try:
            return await asyncio.to_thread(*read)
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("seNorge from %s failed (%s), reading it once more", str(times[first])[:10], exc)
            await asyncio.sleep(READ_RETRY_PAUSE)
            return await asyncio.to_thread(*read)


def _positions(source: np.ndarray, kept: np.ndarray) -> slice:
    """The slice of ``source`` coordinates that holds every value in ``kept``."""
    found = np.flatnonzero(np.isin(source, kept))
    return slice(int(found.min()), int(found.max()) + 1)


def _read_days(
    client: httpx.Client, url: str, variable: str, days: slice, rows: slice, columns: slice
) -> np.ndarray:
    """The float32 values of ``days`` x ``rows`` x ``columns``, from one DAP2 request with a timeout.

    The response is the request's DDS, a ``Data:`` line, and the array in XDR: its length
    twice as big-endian int32, then the values as big-endian float32.
    """
    constraint = (
        f"{variable}.{variable}[{days.start}:1:{days.stop - 1}]"
        f"[{rows.start}:1:{rows.stop - 1}][{columns.start}:1:{columns.stop - 1}]"
    )
    # THREDDS answers 400 to unencoded brackets in a query.
    query = constraint.replace("[", "%5B").replace("]", "%5D")
    response = client.get(f"{url}.dods?{query}")
    response.raise_for_status()
    header, separator, data = response.content.partition(b"\nData:\n")
    if not separator or b"Float32" not in header:
        raise ValueError(f"Unexpected OPeNDAP response for {variable} from {url}: {header[:200]!r}")
    shape = (days.stop - days.start, rows.stop - rows.start, columns.stop - columns.start)
    count = int.from_bytes(data[:4], "big")
    if count != shape[0] * shape[1] * shape[2]:
        raise ValueError(f"OPeNDAP returned {count} values for {variable}, expected {shape}")
    if len(data) < 8 + 4 * count:
        raise ValueError(f"OPeNDAP response for {variable} from {url} was cut off")
    return np.frombuffer(data, dtype=">f4", count=count, offset=8).astype(np.float32).reshape(shape)

def _published(url: str) -> bool:
    """Whether THREDDS serves the OPeNDAP file at ``url``: False for a 404, raised for any other failure."""
    response = httpx.head(f"{url}.dds", timeout=60, follow_redirects=True)
    if response.status_code == 404:
        return False
    response.raise_for_status()
    return True
