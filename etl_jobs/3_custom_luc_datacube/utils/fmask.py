"""
HLS Fmask (Quality Assessment band) bit-decoding.

Reference: NASA HLS V2.0 User Guide, Fmask QA layer. Fmask is an 8-bit
unsigned integer per pixel; each bit (or bit-pair) flags a quality condition.
Pure NumPy -- no network/auth dependency -- so it is unit-testable in
isolation from the download/compositing steps.

Bit layout (bit 0 = least significant bit):
    Bit 0        Cirrus              (set for S30; reserved/unused for L30)
    Bit 1        Cloud
    Bit 2        Adjacent to cloud or cloud shadow
    Bit 3        Cloud shadow
    Bit 4        Snow / ice
    Bit 5        Water
    Bits 6-7     Aerosol level        00 climatology, 01 low, 10 moderate, 11 high

IMPORTANT -- integer in, integer out
------------------------------------
Fmask MUST be read as an integer. A previous version of this module was fed a
float array (the result of opening the asset with `masked=True`, which turns
nodata into NaN) and then did `.astype(np.uint8)`. Casting NaN to uint8 is
undefined behaviour in NumPy -- it yields an arbitrary value, typically 0,
which decodes as "clear, no cloud, climatological aerosol". The effect is a
cloud mask that silently passes cloud through.

`decode_fmask` now handles float input explicitly (treating NaN as fill) and
refuses values that cannot be a valid 8-bit Fmask, so that failure mode
cannot recur silently. Callers should still prefer to open Fmask with
`masked=False`.
"""
from __future__ import annotations

import numpy as np

_BIT_CIRRUS = 0
_BIT_CLOUD = 1
_BIT_ADJACENT = 2
_BIT_SHADOW = 3
_BIT_SNOW = 4
_BIT_WATER = 5

FMASK_FILL_VALUE = 255

AEROSOL_LEVELS = {"climatology": 0b00, "low": 0b01, "moderate": 0b10, "high": 0b11}


def _bit(arr: np.ndarray, position: int) -> np.ndarray:
    return ((arr >> position) & 1).astype(bool)


def _as_uint8(fmask) -> tuple:
    """Coerce an Fmask array to (uint8 array, nan_mask), safely.

    Returns the raw values as uint8 plus a boolean mask marking cells that were
    NaN on input (float rasters opened with masked=True). Raises on values that
    cannot possibly be an 8-bit Fmask rather than wrapping them modulo 256.
    """
    arr = np.asarray(fmask)

    if np.issubdtype(arr.dtype, np.floating):
        nan = ~np.isfinite(arr)
        filled = np.where(nan, FMASK_FILL_VALUE, arr)
        # Non-integral floats mean this is not really a QA band.
        finite = filled[np.isfinite(filled)]
        if finite.size and not np.all(np.equal(np.mod(finite, 1), 0)):
            raise ValueError(
                "Fmask contains non-integral values -- this looks like a "
                "reflectance band, or scaling was applied before decoding."
            )
        vals = filled
    elif np.issubdtype(arr.dtype, np.integer):
        nan = np.zeros(arr.shape, dtype=bool)
        vals = arr
    elif arr.dtype == np.bool_:
        raise ValueError("Fmask must be integer-valued, got a boolean array")
    else:
        raise TypeError(f"Unsupported Fmask dtype {arr.dtype!r}")

    lo, hi = (np.nanmin(vals), np.nanmax(vals)) if vals.size else (0, 0)
    if lo < 0 or hi > 255:
        raise ValueError(
            f"Fmask values out of the valid 0-255 range (min={lo}, max={hi}). "
            "Check that the correct asset was opened and that no scale factor "
            "or nodata substitution was applied."
        )

    return vals.astype(np.uint8), nan


def decode_fmask(fmask) -> dict:
    """Decode a raw Fmask array into named boolean layers.

    Returns
    -------
    dict with keys 'cirrus', 'cloud', 'adjacent_cloud', 'cloud_shadow',
    'snow_ice', 'water' (bool arrays), 'aerosol_level' (uint8, 0-3) and
    'fill' (bool).
    """
    arr, nan = _as_uint8(fmask)
    return {
        "cirrus": _bit(arr, _BIT_CIRRUS),
        "cloud": _bit(arr, _BIT_CLOUD),
        "adjacent_cloud": _bit(arr, _BIT_ADJACENT),
        "cloud_shadow": _bit(arr, _BIT_SHADOW),
        "snow_ice": _bit(arr, _BIT_SNOW),
        "water": _bit(arr, _BIT_WATER),
        "aerosol_level": ((arr >> 6) & 0b11).astype(np.uint8),
        "fill": (arr == FMASK_FILL_VALUE) | nan,
    }


def get_valid_mask(
    fmask,
    mask_cloud: bool = True,
    mask_adjacent: bool = True,
    mask_shadow: bool = True,
    mask_cirrus: bool = True,
    mask_snow: bool = False,
    mask_water: bool = False,
    max_aerosol: str = "moderate",
) -> np.ndarray:
    """Return a boolean mask that is True where a pixel should be KEPT.

    Defaults drop cloud, cloud-adjacency, cloud shadow and cirrus (the standard
    combination for a clean-sky composite) but keep snow/ice and water, since
    both are legitimate land-cover classes over Canada rather than errors.

    `max_aerosol` is the highest aerosol level still considered acceptable.
    Note that 'high' makes the aerosol test a no-op, since 'high' is the top
    of the scale -- the default is 'moderate' so the filter actually does
    something.
    """
    if max_aerosol not in AEROSOL_LEVELS:
        raise ValueError(
            f"max_aerosol must be one of {sorted(AEROSOL_LEVELS)}, got {max_aerosol!r}"
        )

    layers = decode_fmask(fmask)

    valid = ~layers["fill"]
    if mask_cloud:
        valid &= ~layers["cloud"]
    if mask_adjacent:
        valid &= ~layers["adjacent_cloud"]
    if mask_shadow:
        valid &= ~layers["cloud_shadow"]
    if mask_cirrus:
        valid &= ~layers["cirrus"]
    if mask_snow:
        valid &= ~layers["snow_ice"]
    if mask_water:
        valid &= ~layers["water"]

    valid &= layers["aerosol_level"] <= AEROSOL_LEVELS[max_aerosol]
    return valid
