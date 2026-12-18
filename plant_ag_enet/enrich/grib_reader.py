"""In-process GRIB1/GRIB2 decoder and vectorized point sampler via libeccodes.

Adapted from `open-ppr-tile/src/clients/radar_precip.py` to support fast,
dependency-light point extraction from:
  - MRMS 1 km `regular_ll` GRIB2 files (AWS S3 & IEM MTArchive)
  - NCEP Stage IV 4 km `polar_stereographic` (HRAP) GRIB1/GRIB2 files (IEM)
"""

from __future__ import annotations

import ctypes
import gzip
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import CRS, Transformer

ECCODES_LIBRARY_CANDIDATES: tuple[str, ...] = (
    "/opt/homebrew/lib/libeccodes.dylib",
    "/usr/local/lib/libeccodes.dylib",
    "libeccodes.dylib",
    "libeccodes.so",
    "libeccodes.so.0",
)

_STR_BUF_BYTES = 256


@dataclass(slots=True)
class GribGrid:
    """Decoded 2D GRIB precipitation grid with georeferencing metadata."""

    values: np.ndarray  # shape (nj, ni), float64
    missing_value: float
    grid_type: str
    ni: int
    nj: int
    lat_first: float
    lon_first: float
    di_deg: float | None = None
    dj_deg: float | None = None
    dx_m: float | None = None
    dy_m: float | None = None
    lov_deg: float | None = None
    lad_deg: float | None = None
    j_scans_positively: int = 0
    i_scans_negatively: int = 0
    earth_is_oblate: int = 0


class EcCodesReader:
    """Thread-safe-per-instance libeccodes ctypes reader + vectorized point sampler."""

    def __init__(self) -> None:
        self.lib = self._load_library()
        self._bind_signatures()
        self._polar_cache: dict[tuple[Any, ...], tuple[Transformer, float, float]] = {}

    @staticmethod
    def _load_library() -> ctypes.CDLL:
        last_err: OSError | None = None
        for candidate in ECCODES_LIBRARY_CANDIDATES:
            if os.path.sep in candidate and not os.path.exists(candidate):
                continue
            try:
                return ctypes.CDLL(candidate)
            except OSError as exc:
                last_err = exc
        raise RuntimeError(
            f"Could not load libeccodes from {ECCODES_LIBRARY_CANDIDATES}. "
            f"Install via `brew install eccodes` (macOS) or `apt install libeccodes0`. Last error: {last_err}"
        )

    def _bind_signatures(self) -> None:
        lib = self.lib
        vp = ctypes.c_void_p
        cp = ctypes.c_char_p
        ci = ctypes.c_int
        cl = ctypes.c_long
        cd = ctypes.c_double
        cs = ctypes.c_size_t

        lib.codes_handle_new_from_message_copy.argtypes = [vp, vp, cs]
        lib.codes_handle_new_from_message_copy.restype = vp
        lib.codes_handle_delete.argtypes = [vp]
        lib.codes_handle_delete.restype = ci
        lib.codes_get_long.argtypes = [vp, cp, ctypes.POINTER(cl)]
        lib.codes_get_long.restype = ci
        lib.codes_get_double.argtypes = [vp, cp, ctypes.POINTER(cd)]
        lib.codes_get_double.restype = ci
        lib.codes_get_string.argtypes = [vp, cp, cp, ctypes.POINTER(cs)]
        lib.codes_get_string.restype = ci
        lib.codes_get_size.argtypes = [vp, cp, ctypes.POINTER(cs)]
        lib.codes_get_size.restype = ci
        lib.codes_get_double_array.argtypes = [vp, cp, ctypes.POINTER(cd), ctypes.POINTER(cs)]
        lib.codes_get_double_array.restype = ci

    def _get_long(self, handle: int, key: str, default: int | None = None) -> int | None:
        val = ctypes.c_long()
        rc = self.lib.codes_get_long(handle, key.encode(), ctypes.byref(val))
        return int(val.value) if rc == 0 else default

    def _get_double(self, handle: int, key: str, default: float | None = None) -> float | None:
        val = ctypes.c_double()
        rc = self.lib.codes_get_double(handle, key.encode(), ctypes.byref(val))
        return float(val.value) if rc == 0 else default

    def _get_string(self, handle: int, key: str, default: str = "") -> str:
        buf = ctypes.create_string_buffer(_STR_BUF_BYTES)
        sz = ctypes.c_size_t(_STR_BUF_BYTES)
        rc = self.lib.codes_get_string(handle, key.encode(), buf, ctypes.byref(sz))
        return buf.value.decode("ascii", errors="replace") if rc == 0 else default

    def decode_bytes(self, raw_bytes: bytes, *, is_gzipped: bool = False) -> GribGrid:
        """Decode raw GRIB1/GRIB2 bytes into a GribGrid."""
        data = gzip.decompress(raw_bytes) if is_gzipped else raw_bytes
        if len(data) < 64:
            raise ValueError(f"GRIB payload too small ({len(data)} bytes)")

        buf = ctypes.create_string_buffer(data, len(data))
        handle = self.lib.codes_handle_new_from_message_copy(None, buf, len(data))
        if not handle:
            raise RuntimeError("ecCodes failed to decode GRIB message")

        try:
            grid_type = self._get_string(handle, "gridType")
            ni = self._get_long(handle, "Ni")
            nj = self._get_long(handle, "Nj")
            if not ni or not nj:
                raise RuntimeError(f"GRIB message missing Ni/Nj ({ni}, {nj})")

            sz = ctypes.c_size_t()
            rc = self.lib.codes_get_size(handle, b"values", ctypes.byref(sz))
            if rc != 0 or sz.value != ni * nj:
                raise RuntimeError(f"GRIB values size mismatch: got {sz.value}, expected {ni * nj}")

            arr = np.empty(sz.value, dtype=np.float64)
            rc = self.lib.codes_get_double_array(
                handle,
                b"values",
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(sz),
            )
            if rc != 0:
                raise RuntimeError(f"ecCodes codes_get_double_array(values) failed rc={rc}")

            lov = self._get_double(handle, "LoVInDegrees")
            if lov is None:
                lov = self._get_double(handle, "orientationOfTheGridInDegrees")

            return GribGrid(
                values=arr.reshape(nj, ni),
                missing_value=self._get_double(handle, "missingValue", 9999.0) or 9999.0,
                grid_type=grid_type,
                ni=ni,
                nj=nj,
                lat_first=self._get_double(handle, "latitudeOfFirstGridPointInDegrees", 0.0) or 0.0,
                lon_first=self._get_double(handle, "longitudeOfFirstGridPointInDegrees", 0.0) or 0.0,
                di_deg=self._get_double(handle, "iDirectionIncrementInDegrees"),
                dj_deg=self._get_double(handle, "jDirectionIncrementInDegrees"),
                dx_m=self._get_double(handle, "DxInMetres"),
                dy_m=self._get_double(handle, "DyInMetres"),
                lov_deg=lov,
                lad_deg=self._get_double(handle, "LaDInDegrees", 60.0),
                j_scans_positively=self._get_long(handle, "jScansPositively", 0) or 0,
                i_scans_negatively=self._get_long(handle, "iScansNegatively", 0) or 0,
                earth_is_oblate=self._get_long(handle, "earthIsOblate", 0) or 0,
            )
        finally:
            self.lib.codes_handle_delete(handle)

    def decode_file(self, path: str | Path) -> GribGrid:
        p = Path(path)
        return self.decode_bytes(p.read_bytes(), is_gzipped=p.suffix == ".gz")

    def sample_points(
        self,
        grid: GribGrid,
        lats: np.ndarray,
        lons: np.ndarray,
    ) -> np.ndarray:
        """Vectorized nearest-cell sampling at WGS84 (lats, lons).

        Returns float64 array of precipitation values (mm), with `np.nan` for
        out-of-bounds points, GRIB missingValue, or negative radar sentinels.
        """
        lats_arr = np.asarray(lats, dtype=np.float64)
        lons_arr = np.asarray(lons, dtype=np.float64)
        out = np.full(lats_arr.shape, np.nan, dtype=np.float64)
        if lats_arr.size == 0:
            return out

        if grid.grid_type == "regular_ll":
            if not grid.di_deg or not grid.dj_deg:
                return out
            # Match grid longitude convention (0..360 vs -180..180)
            if grid.lon_first > 180.0:
                lons_norm = np.where(lons_arr < 0.0, lons_arr + 360.0, lons_arr)
            else:
                lons_norm = np.where(lons_arr > 180.0, lons_arr - 360.0, lons_arr)

            if grid.j_scans_positively:
                rows = np.rint((lats_arr - grid.lat_first) / grid.dj_deg).astype(np.int64)
            else:
                rows = np.rint((grid.lat_first - lats_arr) / grid.dj_deg).astype(np.int64)

            if grid.i_scans_negatively:
                cols = np.rint((grid.lon_first - lons_norm) / grid.di_deg).astype(np.int64)
            else:
                cols = np.rint((lons_norm - grid.lon_first) / grid.di_deg).astype(np.int64)

        elif grid.grid_type == "polar_stereographic":
            if not grid.dx_m or not grid.dy_m or grid.lov_deg is None:
                return out
            lad = grid.lad_deg if grid.lad_deg is not None else 60.0
            lov = grid.lov_deg - 360.0 if grid.lov_deg > 180.0 else grid.lov_deg
            lon0 = grid.lon_first - 360.0 if grid.lon_first > 180.0 else grid.lon_first

            cache_key = (lov, lad, grid.lat_first, lon0, grid.earth_is_oblate)
            if cache_key not in self._polar_cache:
                if grid.earth_is_oblate:
                    src_crs = CRS.from_epsg(4326)
                    dst_crs = CRS.from_proj4(
                        f"+proj=stere +lat_0=90 +lat_ts={lad} +lon_0={lov} +datum=WGS84 +units=m +no_defs"
                    )
                else:
                    # Standard NCEP HRAP spherical earth (R=6371200m) with zero datum shift
                    src_crs = CRS.from_proj4("+proj=longlat +R=6371200 +no_defs")
                    dst_crs = CRS.from_proj4(
                        f"+proj=stere +lat_0=90 +lat_ts={lad} +lon_0={lov} +R=6371200 +units=m +no_defs"
                    )
                tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
                x0, y0 = tr.transform(lon0, grid.lat_first)
                self._polar_cache[cache_key] = (tr, float(x0), float(y0))

            tr, x0, y0 = self._polar_cache[cache_key]
            lons_signed = np.where(lons_arr > 180.0, lons_arr - 360.0, lons_arr)
            xs, ys = tr.transform(lons_signed, lats_arr)
            xs_arr = np.asarray(xs, dtype=np.float64)
            ys_arr = np.asarray(ys, dtype=np.float64)

            if grid.j_scans_positively:
                rows = np.rint((ys_arr - y0) / grid.dy_m).astype(np.int64)
            else:
                rows = np.rint((y0 - ys_arr) / grid.dy_m).astype(np.int64)
            if grid.i_scans_negatively:
                cols = np.rint((x0 - xs_arr) / grid.dx_m).astype(np.int64)
            else:
                cols = np.rint((xs_arr - x0) / grid.dx_m).astype(np.int64)
        else:
            raise ValueError(f"Unsupported GRIB gridType: {grid.grid_type}")

        in_bounds = (rows >= 0) & (rows < grid.nj) & (cols >= 0) & (cols < grid.ni)
        if not np.any(in_bounds):
            return out

        sampled = grid.values[rows[in_bounds], cols[in_bounds]]
        # Reject GRIB missingValue and negative MRMS sentinel values (e.g. -3.0, -999.0)
        valid = np.isfinite(sampled) & (sampled != grid.missing_value) & (sampled >= 0.0) & (sampled < 2000.0)
        vals = np.where(valid, sampled, np.nan)
        out[in_bounds] = vals
        return out
