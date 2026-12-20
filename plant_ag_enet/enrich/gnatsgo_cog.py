"""Fast 10 m gNATSGO Cloud-Optimized GeoTIFF (COG) sampler with 3×3 boundary detection.

Reads `mukey` pixels directly from Microsoft Planetary Computer's free `gnatsgo-rasters`
10 m COGs (covering CONUS, AK, HI, PR/USVI, and Pacific territories) using pure-Python
HTTP Range requests (`struct` + `zlib` + `pyproj` + `numpy`, zero GDAL/rasterio deps).

Every coordinate samples a **3×3 pixel neighborhood (±10 m)** so that points near a soil
polygon edge, narrow riparian strip, rock outcrop, or shoreline (`len(unique_mukeys) > 1`)
are explicitly flagged as boundary/potentially smoothed and routed to exact vector SDA
point-in-polygon queries, while homogeneous interior pixels resolve in milliseconds.
"""

from __future__ import annotations

import json
import logging
import re
import struct
import threading
import time
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from pyproj import CRS, Transformer
from requests.adapters import HTTPAdapter

from plant_ag_enet.config import USER_AGENT

logger = logging.getLogger(__name__)

PC_STAC_SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_SAS_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/gnatsgo-rasters"
DEFAULT_COG_CACHE_DIR = Path("data/gnatsgo_cog_cache")
STAC_CACHE_MAX_AGE_S = 30 * 86400  # Tile footprints are static; refresh monthly

_STATSGO_MUSYM_RE = re.compile(r"^s\d+$", re.IGNORECASE)
_STATSGO_MUNAME_RE = re.compile(r"\(s\d+\)|no digital data available|notcom", re.IGNORECASE)


def is_coarse_or_placeholder_mapunit(soil: dict[str, Any]) -> bool:
    """Return True if a mapunit is coarse 1:250k STATSGO2 or a No-Digital-Data placeholder.

    Planetary Computer's July 2020 gNATSGO fills unmapped gaps with STATSGO2 (`areasymbol='US'`,
    `musym='s1234'`). When we detect one on the COG, we route the coordinate to live SDA so
    any newer 2021–2026 high-resolution SSURGO survey replaces it automatically.
    """
    areasym = str(soil.get("areasymbol") or "").strip().upper()
    if areasym == "US":
        return True
    musym = str(soil.get("musym") or "").strip()
    if musym and (_STATSGO_MUSYM_RE.match(musym) or musym.upper() == "NOTCOM"):
        return True
    muname = str(soil.get("muname") or "").strip()
    return bool(muname and _STATSGO_MUNAME_RE.search(muname))


@dataclass(slots=True)
class CogSampleResult:
    """Result of sampling a 3×3 neighborhood (±10 m) from the 10 m gNATSGO mukey COG."""

    mukey: str | None
    is_interior: bool
    unique_in_3x3: int
    reason: str  # "interior" | "boundary" | "nodata" | "outside_tiles" | "error"


@dataclass(slots=True)
class _TileMeta:
    tile_id: str
    bbox: tuple[float, float, float, float]  # (minlon, minlat, maxlon, maxlat)
    wkt: str
    transform: tuple[float, float, float, float, float, float]
    shape: tuple[int, int]  # (height, width)
    href: str
    nodata: int


@dataclass(slots=True)
class _CogIfd:
    width: int
    height: int
    tile_w: int
    tile_h: int
    compression: int
    predictor: int
    endian: str
    offsets: tuple[int, ...]
    counts: tuple[int, ...]


def parse_tiff_ifd_bytes(data: bytes) -> tuple[_CogIfd | None, int]:
    """Parse Classic TIFF (magic=42) or BigTIFF (magic=43) tiled int32 IFD metadata.

    Returns:
        `(ifd, bytes_needed)`: if `data` is too short to hold `TileOffsets`/`TileByteCounts`,
        returns `(None, required_byte_end)` so the caller can fetch a larger prefix range.
    """
    if len(data) < 16:
        return (None, 32768)
    endian = "<" if data[:2] == b"II" else ">"
    magic = struct.unpack(endian + "H", data[2:4])[0]

    if magic == 42:
        ifd_off = struct.unpack(endian + "I", data[4:8])[0]
        if ifd_off + 2 > len(data):
            return (None, ifd_off + 4096)
        n_entries = struct.unpack(endian + "H", data[ifd_off : ifd_off + 2])[0]
        end_entries = ifd_off + 2 + n_entries * 12
        if end_entries > len(data):
            return (None, end_entries + 16384)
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
    comp = int(tags[259][2])
    pred = int(tags.get(317, (0, 0, 1))[2])
    tw = int(tags[322][2])
    th = int(tags[323][2])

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
        _CogIfd(
            width=w,
            height=h,
            tile_w=tw,
            tile_h=th,
            compression=comp,
            predictor=pred,
            endian=endian,
            offsets=offsets,
            counts=counts,
        ),
        len(data),
    )


def decode_subtile_int32(raw_bytes: bytes, ifd: _CogIfd) -> np.ndarray:
    """Decompress a single tiled int32 COG subtile into a `(tile_h, tile_w)` numpy array."""
    if ifd.compression == 8:
        buf = zlib.decompress(raw_bytes)
    elif ifd.compression == 1:
        buf = raw_bytes
    else:
        raise ValueError(f"Unsupported TIFF compression codec: {ifd.compression}")
    arr = np.frombuffer(buf, dtype=ifd.endian + "i4").reshape((ifd.tile_h, ifd.tile_w))
    if ifd.predictor == 2:
        arr = np.cumsum(arr, axis=1, dtype=np.int32)
    return arr


class GnatsgoCogSampler:
    """Thread-safe 10 m gNATSGO COG sampler with 3×3 boundary detection and LRU subtile caching."""

    def __init__(
        self,
        *,
        cache_dir: Path = DEFAULT_COG_CACHE_DIR,
        max_cached_subtiles: int = 256,
        timeout: int = 20,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_cached_subtiles = max(16, int(max_cached_subtiles))
        self.timeout = timeout

        self._tls = threading.local()
        self._lock = threading.Lock()
        self._tiles: list[_TileMeta] | None = None
        self._sas_token: str | None = None
        self._sas_expiry_mono: float = 0.0
        self._tf_cache: dict[str, Transformer] = {}
        self._ifd_cache: dict[str, _CogIfd] = {}
        self._subtile_cache: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()

    def _session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": USER_AGENT})
            adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._tls.session = sess
        return sess

    def _ensure_tiles_loaded(self) -> list[_TileMeta]:
        with self._lock:
            if self._tiles is not None:
                return self._tiles

        cache_path = self.cache_dir / "stac_tiles.json"
        raw_items: list[dict[str, Any]] | None = None
        if cache_path.exists():
            try:
                age = time.time() - cache_path.stat().st_mtime
                if age < STAC_CACHE_MAX_AGE_S:
                    parsed = json.loads(cache_path.read_text(encoding="utf-8"))
                    if isinstance(parsed, list) and parsed:
                        raw_items = parsed
            except Exception:  # noqa: BLE001
                raw_items = None

        if raw_items is None:
            sess = self._session()
            fetched: list[dict[str, Any]] = []
            body: dict[str, Any] = {"collections": ["gnatsgo-rasters"], "limit": 500}
            for _ in range(5):
                resp = sess.post(PC_STAC_SEARCH_URL, json=body, timeout=30)
                resp.raise_for_status()
                payload = resp.json()
                for f in payload.get("features") or []:
                    bb = f.get("bbox")
                    props = f.get("properties") or {}
                    mk_asset = (f.get("assets") or {}).get("mukey")
                    if not bb or not mk_asset or not props.get("proj:wkt2"):
                        continue
                    bands = mk_asset.get("raster:bands") or [{}]
                    fetched.append(
                        {
                            "id": str(f["id"]),
                            "bbox": [float(x) for x in bb[:4]],
                            "wkt": str(props["proj:wkt2"]),
                            "transform": [float(x) for x in props["proj:transform"][:6]],
                            "shape": [int(x) for x in props["proj:shape"][:2]],
                            "href": str(mk_asset["href"]),
                            "nodata": int(bands[0].get("nodata", 2147483647)),
                        }
                    )
                nxt = next((lk for lk in (payload.get("links") or []) if lk.get("rel") == "next"), None)
                if not nxt:
                    break
                body = nxt.get("body") or body
            raw_items = fetched
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(raw_items), encoding="utf-8")
            except OSError as exc:
                logger.debug("Could not cache gNATSGO STAC index: %s", exc)

        metas = [
            _TileMeta(
                tile_id=item["id"],
                bbox=(item["bbox"][0], item["bbox"][1], item["bbox"][2], item["bbox"][3]),
                wkt=item["wkt"],
                transform=tuple(item["transform"]),  # type: ignore[arg-type]
                shape=(item["shape"][0], item["shape"][1]),
                href=item["href"],
                nodata=int(item["nodata"]),
            )
            for item in raw_items
        ]
        with self._lock:
            self._tiles = metas
        return metas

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
            # Planetary Computer SAS tokens are valid ~1 hour; refresh proactively at 40 min
            self._sas_expiry_mono = time.monotonic() + 2400.0
        return tok

    def _range_get(self, href: str, start: int, end: int) -> bytes:
        for attempt in range(2):
            tok = self._get_sas_token(force_refresh=(attempt > 0))
            resp = self._session().get(
                f"{href}?{tok}",
                headers={"Range": f"bytes={start}-{end}"},
                timeout=self.timeout,
            )
            if resp.status_code in (401, 403) and attempt == 0:
                continue
            resp.raise_for_status()
            return resp.content
        raise RuntimeError(f"Failed HTTP range read on {href}")

    def _get_transformer(self, wkt: str) -> Transformer:
        with self._lock:
            tf = self._tf_cache.get(wkt)
        if tf is None:
            tf = Transformer.from_crs("EPSG:4326", CRS.from_wkt(wkt), always_xy=True)
            with self._lock:
                self._tf_cache[wkt] = tf
        return tf

    def _get_ifd(self, tmeta: _TileMeta) -> _CogIfd:
        with self._lock:
            cached = self._ifd_cache.get(tmeta.tile_id)
        if cached is not None:
            return cached
        prefix = self._range_get(tmeta.href, 0, 32767)
        ifd, need = parse_tiff_ifd_bytes(prefix)
        if ifd is None:
            prefix = self._range_get(tmeta.href, 0, need - 1)
            ifd, _ = parse_tiff_ifd_bytes(prefix)
        if ifd is None:
            raise RuntimeError(f"Could not parse COG IFD for {tmeta.tile_id}")
        with self._lock:
            self._ifd_cache[tmeta.tile_id] = ifd
        return ifd

    def _get_subtile(self, tmeta: _TileMeta, ifd: _CogIfd, tx: int, ty: int) -> np.ndarray:
        key = (tmeta.tile_id, tx, ty)
        with self._lock:
            cached = self._subtile_cache.get(key)
            if cached is not None:
                self._subtile_cache.move_to_end(key)
                return cached

        tiles_across = (ifd.width + ifd.tile_w - 1) // ifd.tile_w
        idx = ty * tiles_across + tx
        off = ifd.offsets[idx]
        cnt = ifd.counts[idx]
        if cnt == 0:
            arr = np.full((ifd.tile_h, ifd.tile_w), tmeta.nodata, dtype=np.int32)
        else:
            raw = self._range_get(tmeta.href, off, off + cnt - 1)
            arr = decode_subtile_int32(raw, ifd)

        with self._lock:
            self._subtile_cache[key] = arr
            self._subtile_cache.move_to_end(key)
            while len(self._subtile_cache) > self.max_cached_subtiles:
                self._subtile_cache.popitem(last=False)
        return arr

    def _locate_pixel(self, lat: float, lon: float, tiles: list[_TileMeta]) -> tuple[_TileMeta, int, int] | None:
        for tmeta in tiles:
            minx, miny, maxx, maxy = tmeta.bbox
            if minx <= lon <= maxx and miny <= lat <= maxy:
                x, y = self._get_transformer(tmeta.wkt).transform(lon, lat)
                gt = tmeta.transform
                col = int((x - gt[2]) / gt[0])
                row = int((y - gt[5]) / gt[4])
                h, w = tmeta.shape
                if 0 <= col < w and 0 <= row < h:
                    return (tmeta, row, col)
        return None

    def sample_points_batch(
        self,
        coords: list[tuple[float, float]],
        *,
        max_workers: int = 12,
    ) -> dict[tuple[float, float], CogSampleResult]:
        """Sample 3×3 (±10 m) neighborhoods for a batch of `(lat, lon)` coordinates in parallel.

        Deduplicates all needed COG IFD headers and 5.12 km × 5.12 km subtiles across the
        batch before issuing parallel HTTP Range reads.
        """
        if not coords:
            return {}
        tiles = self._ensure_tiles_loaded()
        out: dict[tuple[float, float], CogSampleResult] = {}
        located: list[tuple[tuple[float, float], _TileMeta, int, int]] = []
        needed_tiles: dict[str, _TileMeta] = {}

        for lat, lon in coords:
            loc = self._locate_pixel(lat, lon, tiles)
            if loc is None:
                out[(lat, lon)] = CogSampleResult(None, False, 0, "outside_tiles")
                continue
            tmeta, row, col = loc
            located.append(((lat, lon), tmeta, row, col))
            needed_tiles[tmeta.tile_id] = tmeta

        if not located:
            return out

        # Warm SAS token once before fanning out threads
        self._get_sas_token()

        workers = max(1, min(16, max_workers))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # 1. Fetch any uncached COG IFD headers in parallel
            ifd_futs = {tid: pool.submit(self._get_ifd, tm) for tid, tm in needed_tiles.items()}
            ifds: dict[str, _CogIfd | None] = {}
            for tid, fut in ifd_futs.items():
                try:
                    ifds[tid] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("gNATSGO COG IFD fetch failed for %s: %s", tid, exc)
                    ifds[tid] = None

            # 2. Collect every unique (tile_id, tx, ty) subtile touched by any 3x3 window
            subtile_tasks: dict[tuple[str, int, int], tuple[_TileMeta, _CogIfd]] = {}
            for _coord, tmeta, row, col in located:
                ifd = ifds.get(tmeta.tile_id)
                if ifd is None:
                    continue
                h, w = tmeta.shape
                for dr in (-1, 0, 1):
                    rr = max(0, min(h - 1, row + dr))
                    ty = rr // ifd.tile_h
                    for dc in (-1, 0, 1):
                        cc = max(0, min(w - 1, col + dc))
                        tx = cc // ifd.tile_w
                        subtile_tasks[(tmeta.tile_id, tx, ty)] = (tmeta, ifd)

            sub_futs = {
                key: pool.submit(self._get_subtile, tm, ifd, key[1], key[2])
                for key, (tm, ifd) in subtile_tasks.items()
            }
            subtiles: dict[tuple[str, int, int], np.ndarray | None] = {}
            for key, fut in sub_futs.items():
                try:
                    subtiles[key] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("gNATSGO COG subtile %s fetch failed: %s", key, exc)
                    subtiles[key] = None

        # 3. Extract 3×3 neighborhood and classify interior vs boundary/smoothed
        for coord, tmeta, row, col in located:
            ifd = ifds.get(tmeta.tile_id)
            if ifd is None:
                out[coord] = CogSampleResult(None, False, 0, "error")
                continue
            h, w = tmeta.shape
            vals: list[int] = []
            had_err = False
            for dr in (-1, 0, 1):
                rr = max(0, min(h - 1, row + dr))
                ty, ly = divmod(rr, ifd.tile_h)
                for dc in (-1, 0, 1):
                    cc = max(0, min(w - 1, col + dc))
                    tx, lx = divmod(cc, ifd.tile_w)
                    arr = subtiles.get((tmeta.tile_id, tx, ty))
                    if arr is None:
                        had_err = True
                        break
                    vals.append(int(arr[ly, lx]))
                if had_err:
                    break

            if had_err or len(vals) != 9:
                out[coord] = CogSampleResult(None, False, 0, "error")
                continue

            center = vals[4]
            if center == tmeta.nodata or center <= 0:
                out[coord] = CogSampleResult(None, False, len(set(vals)), "nodata")
                continue

            uniq = set(vals)
            if len(uniq) == 1:
                out[coord] = CogSampleResult(str(center), True, 1, "interior")
            else:
                out[coord] = CogSampleResult(str(center), False, len(uniq), "boundary")

        return out
