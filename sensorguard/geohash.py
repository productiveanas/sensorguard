"""Fast base32 Geohash encoding and Haversine distance utilities."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
_BITS = (16, 8, 4, 2, 1)


def encode_geohash(lat: float, lon: float, precision: int = 5) -> str:
    """Encode WGS-84 latitude/longitude into a standard base32 Geohash string.

    Precision 5 covers roughly a 4.9 km x 4.9 km cell at the equator.
    """
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"Latitude out of range [-90, 90]: {lat}")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError(f"Longitude out of range [-180, 180]: {lon}")
    if precision < 1 or precision > 12:
        raise ValueError(f"Precision must be between 1 and 12: {precision}")

    lat_lo, lat_hi = -90.0, 90.0
    lon_lo, lon_hi = -180.0, 180.0
    chars: list[str] = []
    bit = 0
    ch = 0
    is_even = True

    while len(chars) < precision:
        if is_even:
            mid = 0.5 * (lon_lo + lon_hi)
            if lon >= mid:
                ch |= _BITS[bit]
                lon_lo = mid
            else:
                lon_hi = mid
        else:
            mid = 0.5 * (lat_lo + lat_hi)
            if lat >= mid:
                ch |= _BITS[bit]
                lat_lo = mid
            else:
                lat_hi = mid

        is_even = not is_even
        if bit < 4:
            bit += 1
        else:
            chars.append(_BASE32[ch])
            bit = 0
            ch = 0

    return "".join(chars)


def encode_geohash_series(
    lats: Iterable[float] | np.ndarray,
    lons: Iterable[float] | np.ndarray,
    precision: int = 5,
) -> list[str]:
    """Fast cached Geohash encoding across 100k+ telemetry rows.

    Caches rounded (lat, lon) coordinate pairs because fixed/slowly-moving IoT
    probes emit thousands of rows per physical coordinate.
    """
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    if lat_arr.shape != lon_arr.shape:
        raise ValueError("lats and lons must have identical lengths")

    cache: dict[tuple[float, float], str] = {}
    out: list[str] = []
    append = out.append
    for lat_v, lon_v in zip(lat_arr.tolist(), lon_arr.tolist()):
        key = (round(lat_v, 5), round(lon_v, 5))
        gh = cache.get(key)
        if gh is None:
            gh = encode_geohash(lat_v, lon_v, precision=precision)
            cache[key] = gh
        append(gh)
    return out


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS-84 points in kilometers."""
    r = 6371.0088
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))
