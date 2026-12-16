"""Terrain elevation on the seNorge grid, from Klima i Norge 2025 (NVE, served on MET's THREDDS).

Klimaservicesenteret (KSS) averages each figure in a kommune's climate profile over one 300 m
height band of this grid, so a comparison with those profiles masks seNorge with it. It shares
seNorge's 1 km UTM 33 grid cell for cell.
"""

from __future__ import annotations

import tempfile
from typing import Any

import httpx
import rioxarray  # noqa: F401  # activates the .rio accessor for write_crs
import xarray as xr

from open_geo_service.streaming import BaseDatasetPlugin, normalize_period
from senorge_geoservice_plugin.rasters.senorge import READ_TIMEOUT

ELEVATION_URL = (
    "https://thredds.met.no/thredds/fileServer/KSS/Klima_i_Norge/utgave2025/"
    "OtherReferenceData/GeoInfo/norway_1km_orography.nc"
)


class KssElevationPlugin(BaseDatasetPlugin):
    """Elevation in metres above sea level on the seNorge grid; static, so the store is (y, x)."""

    crs = 32633

    def fetch(self, bbox: list[float], **_: Any) -> xr.Dataset:
        # The file is 22 MB for all Norway. It is downloaded whole, with a timeout, because an
        # OPeNDAP read has none (see senorge.READ_TIMEOUT).
        response = httpx.get(ELEVATION_URL, timeout=READ_TIMEOUT, follow_redirects=True)
        response.raise_for_status()
        with tempfile.NamedTemporaryFile(suffix=".nc") as file:
            file.write(response.content)
            file.flush()
            with xr.open_dataset(file.name, engine="netcdf4") as source:
                ds = source[["orog"]].rename(Xc="x", Yc="y")
                # Float coordinates, as seNorge's, so the two stores align cell for cell.
                ds = ds.assign_coords(x=ds.x.astype("float64"), y=ds.y.astype("float64"))
                ds = ds.rio.write_crs(self.crs)
                return normalize_period(
                    ds, source_variable="orog", variable="elevation", bbox=bbox
                ).load()
