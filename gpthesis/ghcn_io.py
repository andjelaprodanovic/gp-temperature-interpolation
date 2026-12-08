"""
Reader for GHCN-Monthly v4 (mean temperature, TAVG) fixed-width files.

.dat  one line per station-year, 115 characters:
      cols 1-11 station ID | 12-15 year | 16-19 element |
      then 12 x [ VALUE (5 chars, hundredths of deg C, -9999 = missing) | DMFLAG | QCFLAG | DSFLAG ]
.inv  cols 1-11 ID | 13-20 latitude | 22-30 longitude | 32-37 elevation (m) | 39-68 name

The files are looked up under ``paths.GHCN_DIR`` (env var ``GHCN_DIR``), searching sub-folders, so
the archives from NOAA can simply be extracted there.  The thesis used release v4.0.1.20260919;
any other release can be used, but its numbers will differ slightly.
"""
import numpy as np

from . import paths


def find_file(version, ext):
    """Locate ``ghcnm.tavg.v4.*.<version>.<ext>`` (version = "qcu" or "qcf") below GHCN_DIR."""
    hits = sorted(paths.GHCN_DIR.rglob(f"ghcnm.tavg.v4*.{version}.{ext}"))
    if not hits:
        raise FileNotFoundError(
            f"No ghcnm.tavg.v4*.{version}.{ext} found under {paths.GHCN_DIR}. "
            "Download and extract GHCN-M v4 (see README) or set the GHCN_DIR environment variable.")
    if len(hits) > 1:
        raise RuntimeError(f"Several GHCN-M releases found, keep only one under {paths.GHCN_DIR}: "
                           + ", ".join(str(h) for h in hits))
    return hits[0]


def _digits(a):
    """ASCII digit columns (N, k) -> integer array (blank -> 0)."""
    a = a.astype(np.int64)
    a = np.where(a == 32, 48, a) - 48
    out = np.zeros(a.shape[0], dtype=np.int64)
    for j in range(a.shape[1]):
        out = out * 10 + a[:, j]
    return out


def load_dat(version):
    """
    Parse the .dat file of one data set ("qcu" = unadjusted, "qcf" = adjusted).

    Returns dict(ids, year, val (N,12) int16 [-9999 = missing], dm, qc, ds (N,12) uint8).
    The parsed arrays are cached as .npz in GHCN_CACHE_DIR, so only the first call is slow.
    """
    path = find_file(version, "dat")
    paths.GHCN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = paths.GHCN_CACHE_DIR / f"{path.stem}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files}

    buf = np.fromfile(path, dtype=np.uint8).reshape(-1, 116)       # 115 characters + newline
    assert (buf[:, 115] == 10).all()
    ids = buf[:, 0:11].copy().view("S11")[:, 0]
    year = _digits(buf[:, 11:15])
    val = np.empty((len(buf), 12), dtype=np.int16)
    fl = {k: np.empty((len(buf), 12), dtype=np.uint8) for k in ("dm", "qc", "ds")}
    for m in range(12):
        o = 19 + 8 * m                                               # start of month m's 8-char block
        chars = buf[:, o:o + 5]
        neg = (chars == ord("-")).any(axis=1)
        digs = np.where(chars == ord("-"), 32, chars)
        v = _digits(digs)
        val[:, m] = np.where(neg, -v, v)
        fl["dm"][:, m] = buf[:, o + 5]
        fl["qc"][:, m] = buf[:, o + 6]
        fl["ds"][:, m] = buf[:, o + 7]
    out = dict(ids=ids, year=year.astype(np.int16), val=val, **fl)
    np.savez_compressed(cache, **out)
    return out


def load_inv(version="qcu"):
    """Station inventory as a dict of arrays: ids, lat, lon, elev (m), name."""
    ids, lat, lon, elev, name = [], [], [], [], []
    with open(find_file(version, "inv"), "r", encoding="latin-1") as f:
        for line in f:
            ids.append(line[0:11])
            lat.append(float(line[12:20]))
            lon.append(float(line[21:30]))
            elev.append(float(line[31:37]))
            name.append(line[38:68].strip())
    return dict(ids=np.array(ids), lat=np.array(lat), lon=np.array(lon),
                elev=np.array(elev), name=np.array(name))
