"""
Construction of spatial-interpolation tasks from GHCN-M v4.

A *task* is a region + a calendar month:
  1. draw a month (year in `years`, month 1..12) and a centre station;
  2. take the K = n_ctx + n_test stations nearest to the centre that report a value in that month
     (all within r_max km of the centre);
  3. randomly split them into context stations (values given) and test stations (values to predict).
Inputs of a station are local tangent-plane coordinates (east, north) in km relative to the centre,
and its elevation in km.  The target is the monthly mean temperature (deg C) or its anomaly.
"""
import warnings
import numpy as np
from scipy.spatial import cKDTree

from . import ghcn_io as G

R_EARTH = 6371.0          # km
Y0, Y1 = 1991, 2020       # years kept in the station x year x month cube


def build_cube(version):
    """Station x year x month cube (float32, deg C, NaN = missing) for Y0..Y1, plus inventory and QC statistics."""
    d = G.load_dat(version)
    inv = G.load_inv("qcu")
    # map every data row to its row in the inventory (-1 if the station is not in the inventory)
    uniq, inverse = np.unique(d["ids"], return_inverse=True)
    id2i = {s: i for i, s in enumerate(inv["ids"])}
    umap = np.array([id2i.get(u.decode(), -1) for u in uniq])
    st = umap[inverse]
    sel = (d["year"] >= Y0) & (d["year"] <= Y1) & (st >= 0)
    val, qc = d["val"][sel], d["qc"][sel]
    missing = val == -9999
    flagged = (qc != 32) & ~missing              # value present but failed a QC check (only occurs in QCU)
    v = val.astype(np.float32) / 100.0           # hundredths of deg C -> deg C
    v[missing | flagged] = np.nan
    cube = np.full((len(inv["ids"]), Y1 - Y0 + 1, 12), np.nan, dtype=np.float32)
    cube[st[sel], d["year"][sel] - Y0] = v
    stats = dict(n_present=int((~missing).sum()),
                 n_flagged=int(flagged.sum()),
                 n_used=int(np.isfinite(v).sum()),
                 vmin=float(np.nanmin(v)),
                 vmax=float(np.nanmax(v)))
    return cube, inv, stats


def climatology(cube, min_years=15):
    """Station-month mean over Y0..Y1 (NaN if fewer than min_years values)."""
    cnt = np.sum(np.isfinite(cube), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clim = np.nanmean(cube, axis=1)
    clim[cnt < min_years] = np.nan
    return clim


def region_label(lat, lon):
    """Coarse continental label of a point (used only for the breakdown of results)."""
    if 15 <= lat <= 75 and -170 <= lon <= -50:
        return "North America"
    if 34 <= lat <= 72 and -12 <= lon <= 45:
        return "Europe"
    if -56 <= lat < 15 and -85 <= lon <= -30:
        return "South America"
    if -50 <= lat <= 0 and 110 <= lon <= 180:
        return "Australia/Oceania"
    if -35 <= lat < 34 and -20 <= lon <= 55:
        return "Africa/Middle East"
    if lat >= 0 and 45 < lon <= 180:
        return "Asia"
    return "Other"


class Sampler:
    """
    Draws interpolation tasks from a station x year x month cube.

    target = "temp" : monthly mean temperature (deg C)
             "anom" : anomaly w.r.t. the station-month climatology ``clim``
    """

    def __init__(self, cube, inv, target="temp", clim=None):
        self.cube, self.target, self.clim = cube, target, clim
        self.lat, self.lon, self.elev = inv["lat"], inv["lon"], inv["elev"]
        la, lo = np.radians(self.lat), np.radians(self.lon)
        self.xyz = np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]   # unit vectors
        # index of the 5 x 5 degree grid cell of every station (72 cells per latitude band)
        self.cell = (np.floor((self.lat + 90) / 5).astype(int) * 72
                     + np.floor((self.lon + 180) / 5).astype(int))
        self._cache = {}

    def _tree(self, yi, m):
        """Stations reporting in (year index yi, month m): indices, values, KD-tree on unit vectors."""
        key = (yi, m)
        if key not in self._cache:
            v = self.cube[:, yi, m].astype(np.float64)
            if self.target == "anom":
                v = v - self.clim[:, m]
            v[self.elev >= 9000] = np.nan            # 9999 m is the missing-elevation sentinel (292 stations)
            idx = np.where(np.isfinite(v))[0]
            self._cache[key] = (idx, v[idx], cKDTree(self.xyz[idx]))
        return self._cache[key]

    def make_tasks(self, seed, n_tasks, years, n_ctx, n_test, r_max=500.0):
        """
        Draw n_tasks tasks with n_ctx context + n_test test stations each (see module docstring).

        Returns a dict with X (T, K, 3) [east km, north km, elevation km], y (T, K), station
        indices st, distances to the centre dcen, year, month (0-11), centre station, radius rmax.
        The first n_ctx stations of every task are the context set (use ``split``).
        """
        rng = np.random.default_rng(seed)
        K = n_ctx + n_test
        keys = ("X", "y", "st", "dcen")
        out = {k: [] for k in keys}
        out.update(year=[], month=[], center=[], rmax=[])
        tries = 0
        while len(out["year"]) < n_tasks:
            tries += 1
            yr, m = int(rng.choice(years)), int(rng.integers(12))
            idx, v, tree = self._tree(yr - Y0, m)
            if len(idx) < K:
                continue
            cells = self.cell[idx]
            cnt = np.bincount(cells)
            w = 1.0 / cnt[cells]                       # every occupied 5x5 degree cell equally likely
            c = rng.choice(len(idx), p=w / w.sum())
            chord, nn = tree.query(self.xyz[idx[c]], k=K)
            dist = 2 * R_EARTH * np.arcsin(np.clip(chord / 2, 0, 1))   # chord -> great-circle km
            if dist[-1] > r_max:
                continue
            perm = rng.permutation(K)                  # random context / test split
            nn, dist = nn[perm], dist[perm]
            st = idx[nn]
            # local tangent-plane (east, north) coordinates around the centre station
            la0, lo0 = np.radians(self.lat[idx[c]]), np.radians(self.lon[idx[c]])
            e_east = np.array([-np.sin(lo0), np.cos(lo0), 0.0])
            e_north = np.array([-np.sin(la0) * np.cos(lo0), -np.sin(la0) * np.sin(lo0), np.cos(la0)])
            u = self.xyz[st]
            X = np.c_[R_EARTH * (u @ e_east), R_EARTH * (u @ e_north), self.elev[st] / 1000.0]
            out["X"].append(X)
            out["y"].append(v[nn])
            out["st"].append(st)
            out["dcen"].append(dist)
            out["year"].append(yr)
            out["month"].append(m)
            out["center"].append(idx[c])
            out["rmax"].append(dist.max())
        res = {k: np.array(v) for k, v in out.items()}
        res.update(n_ctx=n_ctx, n_test=n_test, target=self.target, tries=tries)
        return res


def split(tasks, n=None):
    """(Xc, yc, Xs, ys) using the first n context stations (default: all n_ctx)."""
    n = tasks["n_ctx"] if n is None else n
    nc = tasks["n_ctx"]
    return tasks["X"][:, :n], tasks["y"][:, :n], tasks["X"][:, nc:], tasks["y"][:, nc:]
