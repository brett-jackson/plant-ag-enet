"""Standalone USGS 3DEP Seamless DEM enricher (elevation, Horn's slope, compass aspect).

Samples Microsoft Planetary Computer's free `3dep-seamless` Cloud-Optimized GeoTIFFs
(10 m nationwide 1/3 arc-second, with automatic 30 m 1 arc-second fallback where 10 m
coverage is absent, e.g., parts of Alaska) via pure-Python HTTP Range requests.

Architecture (zero local DEM raster storage):
  1. Loads pending exact-coordinate observations in a single lock-free `read_session()`
     and groups them by `1° × 1°` geographic tile cell.
  2. Within each `1° × 1°` tile, groups points by `256 × 256` COG subtile (~2.5 km)
     so every subtile HTTP Range request is fetched at most ONCE across all observations
     in that patch, resolving 10–500+ observations per request.
  3. Decodes float32 LZW + TIFF Predictor-3 (floating-point horizontal differencing)
     subtiles using `imagecodecs` (with a pure-Python LZW fallback) and computes:
       - `elev_m`: elevation in meters (NAVD88 / vertical datum)
       - `slope_deg`: terrain slope in degrees via Horn's 3×3 weighted finite difference
       - `aspect_deg`: downhill compass bearing in degrees clockwise from North
         (`0°=N, 90°=E, 180°=S, 270°=W`, or `NULL` on flat terrain `< 0.05°`)
  4. Persists results in short batched `db.session()` transactions into
     `observation_topography` so the live harvester is never blocked.
"""

from __future__ import annotations

import json
import logging
import math
import signal
import sqlite3
import struct
import threading
import time
import zlib
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from plant_ag_enet.config import USER_AGENT
from plant_ag_enet.db.schema import Database, utc_now_iso
from plant_ag_enet.runner import check_internet_reachable

try:
    import imagecodecs  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    imagecodecs = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

PC_STAC_SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_SAS_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/3dep-seamless"
DEFAULT_DEM_CACHE_DIR = Path("data/dem_3dep_cache")
STAC_CACHE_MAX_AGE_S = 30 * 86400
FLAT_SLOPE_THRESHOLD_DEG = 0.05
# 3DEP nodata is typically -999999.0 or -3.4e38; valid Earth elevations lie well within [-500, 9000] m
MIN_VALID_ELEV_M = -500.0
MAX_VALID_ELEV_M = 9000.0


@dataclass(slots=True)
class DemTileMeta:
    tile_id: str
    gsd: float  # ~10.0 (1/3 arc-sec) or ~30.0 (1 arc-sec)
    bbox: tuple[float, float, float, float]  # (minlon, minlat, maxlon, maxlat)
    transform: tuple[float, float, float, float, float, float]  # (a, b, c, d, e, f)
    shape: tuple[int, int]  # (height, width)
    href: str


@dataclass(slots=True)
class DemCogIfd:
    width: int
    height: int
    tile_w: int
    tile_h: int
    bits_per_sample: int
    compression: int
    predictor: int
    sample_format: int
    endian: str
    offsets: tuple[int, ...]
    counts: tuple[int, ...]


@dataclass(slots=True)
class DemEnrichSummary:
    processed: int
    enriched_10m: int
    enriched_30m: int
    no_coverage: int
    errors: int
    tiles_processed: int
    subtiles_fetched: int
    elapsed_seconds: float
    stop_reason: str = "completed"


def _lzw_decode_tiff_pure(data: bytes) -> bytes:
    """Pure-Python MSB-first TIFF LZW decoder fallback (used only if `imagecodecs` is unavailable)."""
    clear_code = 256
    eoi_code = 257
    out = bytearray()
    table: list[bytes] = [bytes([i]) for i in range(256)] + [b"", b""]
    code_size = 9
    bit_buf = 0
    bit_cnt = 0
    pos = 0
    n = len(data)
    prev: bytes | None = None

    while True:
        while bit_cnt < code_size and pos < n:
            bit_buf = (bit_buf << 8) | data[pos]
            bit_cnt += 8
            pos += 1
        if bit_cnt < code_size:
            break
        bit_cnt -= code_size
        code = (bit_buf >> bit_cnt) & ((1 << code_size) - 1)

        if code == clear_code:
            table = [bytes([i]) for i in range(256)] + [b"", b""]
            code_size = 9
            prev = None
            continue
        if code == eoi_code:
            break

        if code < len(table):
            entry = table[code]
        elif code == len(table) and prev is not None:
            entry = prev + prev[:1]
        else:
            raise ValueError(f"Corrupt TIFF LZW stream at code={code}, table_len={len(table)}")

        out.extend(entry)
        if prev is not None:
            table.append(prev + entry[:1])
            nxt_len = len(table)
            # TIFF LZW uses early-change bit-width transitions at 511, 1023, 2047
            if nxt_len in (511, 1023, 2047) and code_size < 12:
                code_size += 1
        prev = entry

    return bytes(out)


def parse_dem_tiff_ifd(data: bytes) -> tuple[DemCogIfd | None, int]:
    """Parse Classic TIFF (42) or BigTIFF (43) tiled float32 IFD metadata."""
    if len(data) < 16:
        return (None, 65536)
    endian = "<" if data[:2] == b"II" else ">"
    magic = struct.unpack(endian + "H", data[2:4])[0]

    if magic == 42:
        ifd_off = struct.unpack(endian + "I", data[4:8])[0]
        if ifd_off + 2 > len(data):
            return (None, ifd_off + 8192)
        n_entries = struct.unpack(endian + "H", data[ifd_off : ifd_off + 2])[0]
        end_entries = ifd_off + 2 + n_entries * 12
        if end_entries > len(data):
            return (None, end_entries + 32768)
        tags: dict[int, tuple[int, int, int]] = {}
        for i in range(n_entries):
            pos = ifd_off + 2 + i * 12
            tag, typ, cnt, val = struct.unpack(endian + "HHII", data[pos : pos + 12])
            tags[tag] = (typ, cnt, val)
        arr_fmt = "I"
        elem_sz = 4
    elif magic == 43:
        ifd_off = struct.unpack(endian + "Q", data[8:16])[0]
        if ifd_off + 8 > len(data):
            return (None, ifd_off + 8192)
        n_entries = struct.unpack(endian + "Q", data[ifd_off : ifd_off + 8])[0]
        end_entries = ifd_off + 8 + n_entries * 20
        if end_entries > len(data):
            return (None, end_entries + 32768)
        tags = {}
        for i in range(n_entries):
            pos = ifd_off + 8 + i * 20
            tag, typ, cnt, val = struct.unpack(endian + "HHQQ", data[pos : pos + 20])
            tags[tag] = (typ, cnt, val)
        arr_fmt = "Q"
        elem_sz = 8
    else:
        raise ValueError(f"Unsupported TIFF magic: {magic}")

    w = int(tags[256][2])
    h = int(tags[257][2])
    bps = int(tags.get(258, (3, 1, 32))[2])
    comp = int(tags.get(259, (3, 1, 1))[2])
    pred = int(tags.get(317, (3, 1, 1))[2])
    tw = int(tags[322][2])
    th = int(tags[323][2])
    sfmt = int(tags.get(339, (3, 1, 3))[2])

    off_typ, n_tiles, off_pos = tags[324]
    cnt_typ, n_cnts, cnt_pos = tags[325]
    off_elem_sz = 8 if off_typ == 16 else (4 if off_typ == 4 else elem_sz)
    cnt_elem_sz = 8 if cnt_typ == 16 else (4 if cnt_typ == 4 else elem_sz)
    off_fmt = "Q" if off_elem_sz == 8 else ("I" if off_elem_sz == 4 else arr_fmt)
    cnt_fmt = "Q" if cnt_elem_sz == 8 else ("I" if cnt_elem_sz == 4 else arr_fmt)

    if n_tiles == 1:
        offsets: tuple[int, ...] = (int(off_pos),)
        counts: tuple[int, ...] = (int(cnt_pos),)
    else:
        need_end = max(off_pos + n_tiles * off_elem_sz, cnt_pos + n_cnts * cnt_elem_sz)
        if need_end > len(data):
            return (None, need_end)
        offsets = struct.unpack(
            f"{endian}{n_tiles}{off_fmt}", data[off_pos : off_pos + n_tiles * off_elem_sz]
        )
        counts = struct.unpack(
            f"{endian}{n_cnts}{cnt_fmt}", data[cnt_pos : cnt_pos + n_cnts * cnt_elem_sz]
        )

    return (
        DemCogIfd(
            width=w,
            height=h,
            tile_w=tw,
            tile_h=th,
            bits_per_sample=bps,
            compression=comp,
            predictor=pred,
            sample_format=sfmt,
            endian=endian,
            offsets=offsets,
            counts=counts,
        ),
        len(data),
    )


def decode_dem_subtile_float32(raw_bytes: bytes, ifd: DemCogIfd) -> np.ndarray:
    """Decompress a tiled float32 COG subtile (LZW/DEFLATE/raw + Predictor 1/3) into `(tile_h, tile_w)` float32."""
    if ifd.compression == 5:
        buf = imagecodecs.lzw_decode(raw_bytes) if imagecodecs is not None else _lzw_decode_tiff_pure(raw_bytes)
    elif ifd.compression in (8, 32946):
        buf = zlib.decompress(raw_bytes)
    elif ifd.compression == 1:
        buf = raw_bytes
    else:
        raise ValueError(f"Unsupported DEM TIFF compression codec: {ifd.compression}")

    expected_bytes = ifd.tile_h * ifd.tile_w * 4
    if len(buf) < expected_bytes:
        raise ValueError(f"Truncated DEM subtile: got {len(buf)} bytes, expected {expected_bytes}")

    if ifd.predictor == 3:
        # TIFF Technical Note 3: per-row horizontal byte differencing over MSB..LSB byte planes
        flat_rows = np.frombuffer(buf[:expected_bytes], dtype=np.uint8).reshape((ifd.tile_h, ifd.tile_w * 4))
        undiff = np.cumsum(flat_rows, axis=1, dtype=np.uint8).reshape((ifd.tile_h, 4, ifd.tile_w))
        if ifd.endian == "<":
            interleaved = np.ascontiguousarray(np.transpose(undiff[:, ::-1, :], (0, 2, 1)))
        else:
            interleaved = np.ascontiguousarray(np.transpose(undiff, (0, 2, 1)))
        arr = interleaved.view(ifd.endian + "f4").reshape((ifd.tile_h, ifd.tile_w))
        return arr.astype(np.float32, copy=False)

    arr = np.frombuffer(buf[:expected_bytes], dtype=ifd.endian + "f4").reshape((ifd.tile_h, ifd.tile_w))
    return arr.astype(np.float32, copy=False)


def compute_horn_slope_aspect(
    win_3x3: np.ndarray,
    *,
    lat_deg: float,
    dx_deg: float,
    dy_deg: float,
) -> tuple[float | None, float | None, float | None]:
    """Compute `(elev_m, slope_deg, aspect_deg)` from a 3×3 elevation window (North-up) using Horn's method.

    - `elev_m`: center pixel elevation in meters (or `None` if nodata/invalid).
    - `slope_deg`: terrain slope in degrees `[0, 90]`, using metric pixel spacing at `lat_deg`.
    - `aspect_deg`: downhill compass azimuth in degrees clockwise from North (`0=N, 90=E, 180=S, 270=W`),
      or `None` when terrain is flat (`slope_deg < 0.05°`) or neighbors are invalid.
    """
    center = float(win_3x3[1, 1])
    if not math.isfinite(center) or center < MIN_VALID_ELEV_M or center > MAX_VALID_ELEV_M:
        return (None, None, None)

    valid = np.isfinite(win_3x3) & (win_3x3 >= MIN_VALID_ELEV_M) & (win_3x3 <= MAX_VALID_ELEV_M)
    if not bool(np.all(valid)):
        return (round(center, 2), None, None)

    cos_lat = max(0.05, math.cos(math.radians(lat_deg)))
    dx_m = abs(dx_deg) * 111320.0 * cos_lat
    dy_m = abs(dy_deg) * 111132.0
    if dx_m <= 0.0 or dy_m <= 0.0:
        return (round(center, 2), None, None)

    z = win_3x3.astype(np.float64)
    # Row 0 = North, Row 2 = South; Col 0 = West, Col 2 = East
    dz_dx = ((z[0, 2] + 2.0 * z[1, 2] + z[2, 2]) - (z[0, 0] + 2.0 * z[1, 0] + z[2, 0])) / (8.0 * dx_m)
    # Positive row goes South, so dz_dy_south = (South - North)/(8*dy) = -dz_dNorth
    dz_dy_south = ((z[2, 0] + 2.0 * z[2, 1] + z[2, 2]) - (z[0, 0] + 2.0 * z[0, 1] + z[0, 2])) / (8.0 * dy_m)

    slope_deg = math.degrees(math.atan(math.hypot(dz_dx, dz_dy_south)))
    if slope_deg < FLAT_SLOPE_THRESHOLD_DEG:
        return (round(center, 2), round(slope_deg, 2), None)

    # Downhill gradient vector in (East, North) is (-dz_dx, +dz_dy_south)
    # Compass bearing clockwise from North = atan2(East, North)
    aspect_deg = (math.degrees(math.atan2(-dz_dx, dz_dy_south)) + 360.0) % 360.0
    return (round(center, 2), round(slope_deg, 2), round(aspect_deg, 1))


def _safe_dem_transform(
    bbox: tuple[float, float, float, float],
    shape: tuple[int, int],
    raw_tf: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    """Derive exact pixel scale from `(bbox, shape)` when STAC `proj:transform` is truncated.

    Planetary Computer's `3dep-seamless` STAC JSON rounds `9.2592593e-05` to `1e-05` on ~10%
    of tiles, shifting pixel indices out of bounds. Computing `(maxlon-minlon)/width` and
    `-(maxlat-minlat)/height` from the exact North-up tile `bbox` and `shape` is immune.
    """
    minlon, minlat, maxlon, maxlat = bbox
    h, w = shape
    if h > 0 and w > 0 and maxlon > minlon and maxlat > minlat:
        dx = (maxlon - minlon) / float(w)
        dy = -(maxlat - minlat) / float(h)
        if abs(raw_tf[0] - dx) > 0.02 * dx or abs(raw_tf[4] - dy) > 0.02 * abs(dy):
            return (dx, 0.0, minlon, 0.0, dy, maxlat)
    return raw_tf


class Dem3depSampler:
    """Thread-safe USGS 3DEP Seamless COG sampler with on-demand STAC tile index & LRU subtile cache."""

    def __init__(
        self,
        *,
        cache_dir: Path = DEFAULT_DEM_CACHE_DIR,
        max_cached_subtiles: int = 512,
        timeout: int = 25,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_cached_subtiles = max(32, int(max_cached_subtiles))
        self.timeout = timeout

        self._tls = threading.local()
        self._lock = threading.Lock()
        self._sas_token: str | None = None
        self._sas_expiry_mono: float = 0.0
        self._tiles_by_id: dict[str, DemTileMeta] = {}
        self._queried_blocks: set[tuple[int, int]] = set()
        self._ifd_cache: dict[str, DemCogIfd] = {}
        self._subtile_cache: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()
        self.subtiles_fetched: int = 0
        self._load_stac_cache()

    def _session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": USER_AGENT})
            adapter = HTTPAdapter(pool_connections=32, pool_maxsize=64)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._tls.session = sess
        return sess

    def _stac_cache_path(self) -> Path:
        return self.cache_dir / "stac_tiles.json"

    def _load_stac_cache(self) -> None:
        p = self._stac_cache_path()
        if not p.exists():
            return
        try:
            if (time.time() - p.stat().st_mtime) > STAC_CACHE_MAX_AGE_S:
                return
            data = json.loads(p.read_text(encoding="utf-8"))
            for item in data.get("tiles", []):
                bb = tuple(float(x) for x in item["bbox"][:4])
                shp = (int(item["shape"][0]), int(item["shape"][1]))
                raw_tf = tuple(float(x) for x in item["transform"][:6])
                meta = DemTileMeta(
                    tile_id=str(item["id"]),
                    gsd=float(item["gsd"]),
                    bbox=bb,  # type: ignore[arg-type]
                    transform=_safe_dem_transform(bb, shp, raw_tf),  # type: ignore[arg-type]
                    shape=shp,
                    href=str(item["href"]),
                )
                self._tiles_by_id[meta.tile_id] = meta
            for blk in data.get("queried_blocks", []):
                if isinstance(blk, list) and len(blk) == 2:
                    self._queried_blocks.add((int(blk[0]), int(blk[1])))
        except Exception:
            logger.debug("Could not load 3DEP STAC cache", exc_info=True)

    def _save_stac_cache(self) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with self._lock:
                payload = {
                    "tiles": [
                        {
                            "id": t.tile_id,
                            "gsd": t.gsd,
                            "bbox": list(t.bbox),
                            "transform": list(t.transform),
                            "shape": list(t.shape),
                            "href": t.href,
                        }
                        for t in self._tiles_by_id.values()
                    ],
                    "queried_blocks": [list(b) for b in sorted(self._queried_blocks)],
                }
            tmp = self._stac_cache_path().with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(self._stac_cache_path())
        except OSError:
            logger.debug("Could not save 3DEP STAC cache", exc_info=True)

    def _block_key(self, lat: float, lon: float) -> tuple[int, int]:
        # Query STAC in 4° × 4° blocks (~16–32 tiles per query) to minimize STAC calls
        return (math.floor(lat / 4.0) * 4, math.floor(lon / 4.0) * 4)

    def _ensure_block_indexed(self, lat: float, lon: float) -> None:
        blk = self._block_key(lat, lon)
        with self._lock:
            if blk in self._queried_blocks:
                return
        lat0, lon0 = blk
        bbox = [float(lon0), float(lat0), float(lon0 + 4), float(lat0 + 4)]
        sess = self._session()
        body: dict[str, Any] = {"collections": ["3dep-seamless"], "bbox": bbox, "limit": 200}
        found: list[DemTileMeta] = []
        for _ in range(4):
            resp = sess.post(PC_STAC_SEARCH_URL, json=body, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            for f in payload.get("features") or []:
                bb = f.get("bbox")
                props = f.get("properties") or {}
                asset = (f.get("assets") or {}).get("data")
                tf = props.get("proj:transform")
                shp = props.get("proj:shape")
                if not bb or not asset or not tf or not shp:
                    continue
                gsd = float(props.get("gsd") or (10.0 if str(f["id"]).endswith("-13") else 30.0))
                bb_t = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
                shp_t = (int(shp[0]), int(shp[1]))
                raw_tf_t = (float(tf[0]), float(tf[1]), float(tf[2]), float(tf[3]), float(tf[4]), float(tf[5]))
                found.append(
                    DemTileMeta(
                        tile_id=str(f["id"]),
                        gsd=gsd,
                        bbox=bb_t,
                        transform=_safe_dem_transform(bb_t, shp_t, raw_tf_t),
                        shape=shp_t,
                        href=str(asset["href"]),
                    )
                )
            nxt = next((lk for lk in (payload.get("links") or []) if lk.get("rel") == "next"), None)
            if not nxt:
                break
            body = nxt.get("body") or body

        with self._lock:
            for meta in found:
                self._tiles_by_id[meta.tile_id] = meta
            self._queried_blocks.add(blk)
        self._save_stac_cache()

    def find_tile_for_point(self, lat: float, lon: float) -> DemTileMeta | None:
        """Return the finest-resolution (prefer 10 m over 30 m) 3DEP tile covering `(lat, lon)`."""
        self._ensure_block_indexed(lat, lon)
        best: DemTileMeta | None = None
        with self._lock:
            candidates = list(self._tiles_by_id.values())
        for t in candidates:
            minlon, minlat, maxlon, maxlat = t.bbox
            if minlon <= lon <= maxlon and minlat <= lat <= maxlat and (best is None or t.gsd < best.gsd):
                best = t
        return best

    def _get_sas_token(self, *, force_refresh: bool = False) -> str:
        now = time.monotonic()
        with self._lock:
            if not force_refresh and self._sas_token and now < self._sas_expiry_mono:
                return self._sas_token
        resp = self._session().get(PC_SAS_TOKEN_URL, timeout=self.timeout)
        resp.raise_for_status()
        tok = str(resp.json()["token"])
        with self._lock:
            self._sas_token = tok
            self._sas_expiry_mono = time.monotonic() + 2400.0
        return tok

    def _range_get(self, href: str, start: int, end: int) -> bytes:
        last_exc: Exception | None = None
        for attempt in range(3):
            tok = self._get_sas_token(force_refresh=(attempt > 0))
            sep = "&" if "?" in href else "?"
            url = f"{href}{sep}{tok}"
            try:
                resp = self._session().get(
                    url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=self.timeout,
                )
                if resp.status_code in (401, 403):
                    continue
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.content
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(0.8 * (attempt + 1))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Failed HTTP range request {start}-{end} for {href}")

    def get_ifd(self, tile: DemTileMeta) -> DemCogIfd:
        with self._lock:
            cached = self._ifd_cache.get(tile.tile_id)
            if cached is not None:
                return cached
        hdr = self._range_get(tile.href, 0, 65535)
        ifd, need_end = parse_dem_tiff_ifd(hdr)
        if ifd is None:
            hdr = self._range_get(tile.href, 0, max(need_end, 131071))
            ifd, _ = parse_dem_tiff_ifd(hdr)
        if ifd is None:
            raise RuntimeError(f"Could not parse TIFF IFD for 3DEP tile {tile.tile_id}")
        with self._lock:
            self._ifd_cache[tile.tile_id] = ifd
        return ifd

    def get_subtile(self, tile: DemTileMeta, ifd: DemCogIfd, tx: int, ty: int) -> np.ndarray | None:
        tiles_x = math.ceil(ifd.width / ifd.tile_w)
        tiles_y = math.ceil(ifd.height / ifd.tile_h)
        if tx < 0 or ty < 0 or tx >= tiles_x or ty >= tiles_y:
            return None

        key = (tile.tile_id, tx, ty)
        with self._lock:
            hit = self._subtile_cache.get(key)
            if hit is not None:
                self._subtile_cache.move_to_end(key)
                return hit

        idx = ty * tiles_x + tx
        off = ifd.offsets[idx]
        cnt = ifd.counts[idx]
        if cnt <= 0:
            arr = np.full((ifd.tile_h, ifd.tile_w), np.nan, dtype=np.float32)
        else:
            raw = self._range_get(tile.href, off, off + cnt - 1)
            arr = decode_dem_subtile_float32(raw, ifd)

        with self._lock:
            self._subtile_cache[key] = arr
            self._subtile_cache.move_to_end(key)
            self.subtiles_fetched += 1
            while len(self._subtile_cache) > self.max_cached_subtiles:
                self._subtile_cache.popitem(last=False)
        return arr

    def sample_point_on_tile(
        self,
        tile: DemTileMeta,
        ifd: DemCogIfd,
        lat: float,
        lon: float,
    ) -> tuple[float | None, float | None, float | None]:
        """Sample `(elev_m, slope_deg, aspect_deg)` for `(lat, lon)` on a known `DemTileMeta`."""
        a, _b, c, _d, e, f = tile.transform
        px = math.floor((lon - c) / a)
        py = math.floor((lat - f) / e)
        if px < 0 or py < 0 or px >= ifd.width or py >= ifd.height:
            return (None, None, None)

        tx, ty = px // ifd.tile_w, py // ifd.tile_h
        lx, ly = px - tx * ifd.tile_w, py - ty * ifd.tile_h
        center_tile = self.get_subtile(tile, ifd, tx, ty)
        if center_tile is None:
            return (None, None, None)

        # Fast path: interior of subtile (98.4% of pixels) needs zero neighbor subtiles
        if 1 <= lx < ifd.tile_w - 1 and 1 <= ly < ifd.tile_h - 1:
            win = center_tile[ly - 1 : ly + 2, lx - 1 : lx + 2]
        else:
            win = np.full((3, 3), np.nan, dtype=np.float32)
            for dy_i in (-1, 0, 1):
                for dx_i in (-1, 0, 1):
                    gx = px + dx_i
                    gy = py + dy_i
                    if 0 <= gx < ifd.width and 0 <= gy < ifd.height:
                        ntx, nty = gx // ifd.tile_w, gy // ifd.tile_h
                        nlx, nly = gx - ntx * ifd.tile_w, gy - nty * ifd.tile_h
                        sub = center_tile if (ntx == tx and nty == ty) else self.get_subtile(tile, ifd, ntx, nty)
                        if sub is not None:
                            win[dy_i + 1, dx_i + 1] = sub[nly, nlx]

        return compute_horn_slope_aspect(win, lat_deg=lat, dx_deg=a, dy_deg=e)


class Dem3depEnricher:
    """Standalone resumable 3DEP DEM backfill writing to `observation_topography`."""

    def __init__(
        self,
        db: Database,
        *,
        sampler: Dem3depSampler | None = None,
        cache_dir: Path = DEFAULT_DEM_CACHE_DIR,
    ) -> None:
        self.db = db
        self.sampler = sampler or Dem3depSampler(cache_dir=cache_dir)

    def _configure_logger(self, log_file: Path | None) -> logging.Logger:
        log = logging.getLogger("plant_ag_enet.dem_3dep")
        log.setLevel(logging.INFO)
        log.handlers.clear()
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        log.addHandler(sh)
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            log.addHandler(fh)
        return log

    def enrich_all(
        self,
        *,
        limit: int | None = None,
        include_obscured: bool = False,
        workers: int = 20,
        commit_batch_size: int = 10_000,
        log_file: Path | None = None,
    ) -> DemEnrichSummary:
        """Backfill `observation_topography` spatially by 1° tile × 256×256 subtile."""
        self.db.init_db()
        log = self._configure_logger(log_file)
        t0 = time.monotonic()

        stop_event = threading.Event()
        stop_reason = "completed"

        def _handle_sig(signum: int, _frame: Any) -> None:
            nonlocal stop_reason
            stop_reason = f"signal:{signal.Signals(signum).name}"
            log.info("Received %s; finishing current 1° tile and exiting cleanly...", stop_reason)
            stop_event.set()

        is_main = threading.current_thread() is threading.main_thread()
        prev_int = signal.signal(signal.SIGINT, _handle_sig) if is_main else None
        prev_term = signal.signal(signal.SIGTERM, _handle_sig) if is_main else None

        try:
            obs_clause = "" if include_obscured else "AND COALESCE(o.obscured, 0) = 0"
            lim_clause = f"LIMIT {int(limit)}" if limit is not None and limit > 0 else ""

            t_read = time.monotonic()
            with self.db.read_session() as rconn:
                pending = rconn.execute(
                    f"""
                    SELECT o.inat_id, o.latitude, o.longitude
                    FROM observations o
                    WHERE o.latitude IS NOT NULL
                      AND o.longitude IS NOT NULL
                      {obs_clause}
                      AND NOT EXISTS (
                          SELECT 1 FROM observation_topography t WHERE t.inat_id = o.inat_id
                      )
                    {lim_clause}
                    """
                ).fetchall()

            total_pending = len(pending)
            log.info(
                "Loaded %s pending observations for 3DEP DEM enrichment in %.1fs (workers=%d, db=%s)",
                f"{total_pending:,}",
                time.monotonic() - t_read,
                workers,
                self.db.path,
            )
            if total_pending == 0:
                return DemEnrichSummary(0, 0, 0, 0, 0, 0, 0, round(time.monotonic() - t0, 2), "completed")

            # Group all pending points by 1° × 1° geographic cell so every COG tile & subtile
            # is fetched in tight spatial locality and never downloaded twice.
            by_deg_cell: dict[tuple[int, int], list[tuple[int, float, float]]] = defaultdict(list)
            for row in pending:
                lat = float(row[1])
                lon = float(row[2])
                by_deg_cell[(math.floor(lat), math.floor(lon))].append((int(row[0]), lat, lon))
            del pending

            # Process densest 1° cells first for maximum immediate coverage per HTTP call
            ordered_cells = sorted(by_deg_cell.items(), key=lambda kv: -len(kv[1]))
            log.info(
                "Grouped %s observations into %d unique 1°×1° cells (top cell: %s obs)",
                f"{total_pending:,}",
                len(ordered_cells),
                f"{len(ordered_cells[0][1]):,}",
            )

            processed = 0
            enr_10m = 0
            enr_30m = 0
            no_cov = 0
            errors = 0
            tiles_done = 0
            pending_writes: list[tuple[Any, ...]] = []
            last_log_ts = time.monotonic()

            def _flush_writes() -> None:
                if not pending_writes:
                    return
                for attempt in range(6):
                    try:
                        with self.db.session() as wconn:
                            wconn.executemany(
                                """
                                INSERT INTO observation_topography (
                                    inat_id, elev_m, slope_deg, aspect_deg, dem_source, enriched_at
                                ) VALUES (?, ?, ?, ?, ?, ?)
                                ON CONFLICT(inat_id) DO UPDATE SET
                                    elev_m = excluded.elev_m,
                                    slope_deg = excluded.slope_deg,
                                    aspect_deg = excluded.aspect_deg,
                                    dem_source = excluded.dem_source,
                                    enriched_at = excluded.enriched_at
                                """,
                                pending_writes,
                            )
                        pending_writes.clear()
                        return
                    except sqlite3.OperationalError as exc:
                        if "locked" not in str(exc).lower() or attempt == 5:
                            raise
                        time.sleep(2.0 * (attempt + 1))

            with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="dem3dep") as pool:
                for cell_idx, ((lat_floor, lon_floor), pts) in enumerate(ordered_cells, start=1):
                    if stop_event.is_set():
                        break

                    # Wait cleanly if local internet drops mid-backfill
                    if not check_internet_reachable():
                        backoff = 15.0
                        log.warning("[Network] Internet unreachable; pausing DEM backfill until restored...")
                        while not stop_event.is_set() and not check_internet_reachable():
                            stop_event.wait(timeout=backoff)
                            backoff = min(120.0, backoff * 2.0)
                        if stop_event.is_set():
                            break
                        log.info("[Network] Internet restored; resuming DEM backfill.")

                    if not (-90.0 <= lat_floor <= 89.0 and -180.0 <= lon_floor <= 179.0):
                        now_iso = utc_now_iso()
                        for oid, _lat, _lon in pts:
                            pending_writes.append((oid, None, None, None, "no_coverage", now_iso))
                            no_cov += 1
                            processed += 1
                        _flush_writes()
                        continue

                    # Partition points in this 1° cell by resolved DemTileMeta (usually 1 tile!)
                    pts_by_tile: dict[str | None, tuple[DemTileMeta | None, list[tuple[int, float, float]]]] = {}
                    # Pre-probe center of the 1° cell once to warm the 4°×4° STAC block
                    try:
                        self.sampler.find_tile_for_point(lat_floor + 0.5, lon_floor + 0.5)
                    except Exception as exc:  # noqa: BLE001
                        log.warning("STAC lookup error for cell (%d, %d): %s", lat_floor, lon_floor, exc)
                        errors += len(pts)
                        continue

                    for oid, lat, lon in pts:
                        try:
                            tmeta = self.sampler.find_tile_for_point(lat, lon)
                        except Exception:  # noqa: BLE001
                            tmeta = None
                        tid = tmeta.tile_id if tmeta is not None else None
                        if tid not in pts_by_tile:
                            pts_by_tile[tid] = (tmeta, [])
                        pts_by_tile[tid][1].append((oid, lat, lon))

                    now_iso = utc_now_iso()
                    for tid, (tmeta, t_pts) in pts_by_tile.items():
                        if stop_event.is_set():
                            break
                        if tmeta is None:
                            for oid, _lat, _lon in t_pts:
                                pending_writes.append((oid, None, None, None, "no_coverage", now_iso))
                                no_cov += 1
                                processed += 1
                            continue

                        try:
                            ifd = self.sampler.get_ifd(tmeta)
                        except Exception as exc:  # noqa: BLE001
                            log.warning("IFD fetch failed for %s (%d pts): %s", tmeta.tile_id, len(t_pts), exc)
                            errors += len(t_pts)
                            continue

                        a, _b, c, _d, e, f = tmeta.transform
                        # Group all points on this tile by (tx, ty) subtile so parallel threads
                        # fetch each unique 256×256 subtile ONCE with zero duplicate Range GETs!
                        by_subtile: dict[tuple[int, int], list[tuple[int, float, float]]] = defaultdict(list)
                        for oid, lat, lon in t_pts:
                            px = math.floor((lon - c) / a)
                            py = math.floor((lat - f) / e)
                            tx, ty = px // ifd.tile_w, py // ifd.tile_h
                            by_subtile[(tx, ty)].append((oid, lat, lon))

                        # Prefetch & sample in waves of 128 subtiles so the 512-slot LRU cache
                        # NEVER evicts a prefetched subtile before its observations are sampled!
                        unique_subtiles = sorted(by_subtile.keys())

                        def _prefetch(st_key: tuple[int, int], _tm: DemTileMeta = tmeta, _ifd: DemCogIfd = ifd) -> bool:
                            try:
                                self.sampler.get_subtile(_tm, _ifd, st_key[0], st_key[1])
                                return True
                            except Exception:  # noqa: BLE001
                                return False

                        src_label = "3dep_10m" if tmeta.gsd <= 15.0 else "3dep_30m"
                        for w_start in range(0, len(unique_subtiles), 128):
                            if stop_event.is_set():
                                break
                            wave = unique_subtiles[w_start : w_start + 128]
                            list(pool.map(_prefetch, wave))
                            for st_key in wave:
                                for oid, lat, lon in by_subtile[st_key]:
                                    try:
                                        elev, slope, aspect = self.sampler.sample_point_on_tile(tmeta, ifd, lat, lon)
                                    except Exception:  # noqa: BLE001
                                        errors += 1
                                        continue
                                    processed += 1
                                    if elev is None:
                                        pending_writes.append((oid, None, None, None, "no_coverage", now_iso))
                                        no_cov += 1
                                    else:
                                        pending_writes.append((oid, elev, slope, aspect, src_label, now_iso))
                                        if src_label == "3dep_10m":
                                            enr_10m += 1
                                        else:
                                            enr_30m += 1
                                    if len(pending_writes) >= commit_batch_size:
                                        _flush_writes()

                        tiles_done += 1

                    _flush_writes()

                    now_m = time.monotonic()
                    if (now_m - last_log_ts) >= 15.0 or cell_idx == len(ordered_cells):
                        dt = max(0.1, now_m - t0)
                        rate = processed / dt
                        eta_m = ((total_pending - processed) / rate / 60.0) if rate > 0 else 0.0
                        log.info(
                            "[DEM 3DEP] cell %d/%d | %s/%s obs (%.1f%%) | 10m=%s 30m=%s no_cov=%s err=%s | %.0f obs/s | subtiles=%s | ETA ~%.1f min",
                            cell_idx,
                            len(ordered_cells),
                            f"{processed:,}",
                            f"{total_pending:,}",
                            (processed / max(1, total_pending)) * 100.0,
                            f"{enr_10m:,}",
                            f"{enr_30m:,}",
                            f"{no_cov:,}",
                            f"{errors:,}",
                            rate,
                            f"{self.sampler.subtiles_fetched:,}",
                            eta_m,
                        )
                        last_log_ts = now_m

            _flush_writes()
        finally:
            if is_main and prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
            if is_main and prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)

        elapsed = round(time.monotonic() - t0, 2)
        log.info(
            "3DEP DEM enrichment finished (%s) in %.1fs: processed=%s, 10m=%s, 30m=%s, no_cov=%s, err=%s, subtiles=%s",
            stop_reason,
            elapsed,
            f"{processed:,}",
            f"{enr_10m:,}",
            f"{enr_30m:,}",
            f"{no_cov:,}",
            f"{errors:,}",
            f"{self.sampler.subtiles_fetched:,}",
        )
        return DemEnrichSummary(
            processed=processed,
            enriched_10m=enr_10m,
            enriched_30m=enr_30m,
            no_coverage=no_cov,
            errors=errors,
            tiles_processed=tiles_done,
            subtiles_fetched=self.sampler.subtiles_fetched,
            elapsed_seconds=elapsed,
            stop_reason=stop_reason,
        )
