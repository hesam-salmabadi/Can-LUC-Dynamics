"""
NASA Earthdata authentication helper.

HLS granules live behind NASA Earthdata Login (EDL), even when read from the
LP DAAC AWS `us-west-2` cloud bucket.

--------------------------------------------------------------------------
ONE-TIME SETUP (run before any download/processing step):
--------------------------------------------------------------------------
1. Create a free Earthdata account at https://urs.earthdata.nasa.gov/
2. pip install earthaccess
3. Authenticate once, interactively:

       python -c "import earthaccess; earthaccess.login(persist=True)"

   `persist=True` writes credentials to ~/.netrc so every later run picks
   them up automatically. Alternatively set EARTHDATA_USERNAME /
   EARTHDATA_PASSWORD and use strategy="environment".
--------------------------------------------------------------------------
"""
from __future__ import annotations

import os

import earthaccess


def login(strategy: str = "netrc"):
    """Authenticate against Earthdata Login.

    strategy: "netrc" (~/.netrc), "environment" (EARTHDATA_USERNAME /
    EARTHDATA_PASSWORD) or "interactive". Falls back to interactive if the
    chosen strategy has no credentials yet.
    """
    try:
        auth = earthaccess.login(strategy=strategy, persist=True)
    except Exception:  # noqa: BLE001
        print(f"[earthdata_auth] '{strategy}' auth unavailable, falling back to interactive login.")
        auth = earthaccess.login(strategy="interactive", persist=True)

    if not auth.authenticated:
        raise RuntimeError(
            "Earthdata authentication failed. See the setup instructions at the "
            "top of utils/earthdata_auth.py."
        )
    return auth


def get_download_session(auth=None):
    """A `requests` session that follows EDL's redirect-and-token dance.

    Preferred over hand-rolling an Authorization header: LP DAAC redirects
    asset URLs through urs.earthdata.nasa.gov, and earthaccess's session
    already handles the cookie/token exchange across those hops.
    """
    auth = auth or login()
    return auth.get_session()


def get_fsspec_https_session(auth=None):
    """An fsspec HTTPS filesystem authenticated against LP DAAC."""
    auth = auth or login()
    return earthaccess.get_fsspec_https_session()


def get_gdal_env(auth=None) -> dict:
    """GDAL/rasterio environment for direct /vsicurl access to HLS assets.

    Step 2 downloads granules to local disk rather than warping straight off
    /vsicurl, so this is only needed if you are reading remote COGs yourself.

    Note GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR is important for COG access
    over HTTP: without it GDAL issues a directory listing per open, which the
    LP DAAC endpoint answers slowly or not at all.
    """
    auth = auth or login()
    token = auth.token.get("access_token") if getattr(auth, "token", None) else None
    env = {
        "GDAL_HTTP_UNSAFESSL": "NO",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
        "GDAL_HTTP_COOKIEFILE": os.path.expanduser("~/.hls_cookies"),
        "GDAL_HTTP_COOKIEJAR": os.path.expanduser("~/.hls_cookies"),
        "GDAL_HTTP_MAX_RETRY": "5",
        "GDAL_HTTP_RETRY_DELAY": "3",
    }
    if token:
        env["GDAL_HTTP_HEADERS"] = f"Authorization: Bearer {token}"
    return env


if __name__ == "__main__":
    auth = login()
    print(f"Authenticated as: {os.environ.get('EARTHDATA_USERNAME', '(via .netrc)')}")
