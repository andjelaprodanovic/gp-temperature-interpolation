"""
Gaussian-process regression on station networks (inputs: east, north [km], elevation [km]).

Covariance (all models except LIN):
    k(x,x') = sf^2 * k0(r) + sb^2 + [se^2 * z z']
    r = sqrt(dh^2/ell^2 [+ dz^2/ell_z^2]),  dh = horizontal distance, dz = elevation difference
    sb^2   : prior variance of an unknown constant mean (deg C^2)
    se^2 z z' : linear dependence on elevation z [km]  (lapse rate), prior std se (deg C / km)
Linear model (LIN):  k = sb^2 + sx^2 (east east' + north north')/100^2 + sz^2 z z'   (Bayesian linear regression)
Algorithm 2.1 is unchanged; only the covariance function differs.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize

TWO_PI = 2.0 * np.pi


def _base(family, r, alpha=None):
    """Unit-variance stationary correlation k0(r) of the given family at scaled distance r."""
    if family == "SE":
        return np.exp(-0.5 * r**2)
    if family == "M12":
        return np.exp(-r)
    if family == "M32":
        a = np.sqrt(3.0) * r
        return (1 + a) * np.exp(-a)
    if family == "M52":
        a = np.sqrt(5.0) * r
        return (1 + a + a**2 / 3.0) * np.exp(-a)
    if family == "RQ":
        return (1 + 0.5 * r**2 / alpha) ** (-alpha)
    raise ValueError(family)


# name: (lower, upper, initial)
BOUNDS = {
    "ell":   (5.0, 3000.0, 150.0),   # horizontal length scale [km]
    "sf":    (0.05, 30.0, 2.0),      # signal std [deg C]
    "alpha": (0.1, 100.0, 1.0),      # RQ shape parameter
    "ell_z": (0.02, 30.0, 1.0),      # elevation length scale (ARD) [km]
    "sn":    (0.02, 10.0, 0.5),      # noise std [deg C]
    "sb":    (1.0, 200.0, 20.0),     # prior std of the constant mean [deg C]
    "se":    (0.05, 100.0, 6.0),     # prior std of the lapse rate [deg C / km]
    "sx":    (0.01, 20.0, 1.0),      # LIN: prior std of horizontal slopes [deg C / 100 km]
    "sz":    (0.05, 100.0, 6.0),     # LIN: prior std of the elevation slope [deg C / km]
}


class SpatialModel:
    """
    A GP model on 3-D station inputs (east km, north km, elevation km).

    family   : "SE", "M12", "M32", "M52", "RQ" or "LIN" (Bayesian linear regression)
    elev_lin : add the linear elevation (lapse-rate) term se^2 z z'
    ard      : include elevation difference in the distance with its own length scale ell_z
    The hyper-parameter vector p is ordered as ``self.names``.
    """

    def __init__(self, key, label, family, elev_lin=True, ard=False):
        self.key, self.label, self.family = key, label, family
        self.elev_lin, self.ard = elev_lin, ard
        if family == "LIN":
            names = ["sx", "sz"]
        else:
            names = ["ell", "sf"]
            if family == "RQ":
                names.append("alpha")
            if ard:
                names.append("ell_z")
        names += ["sn", "sb"]
        if elev_lin and family != "LIN":
            names.append("se")
        self.names = names
        self.lo = np.array([BOUNDS[n][0] for n in names])
        self.hi = np.array([BOUNDS[n][1] for n in names])
        self.x0 = np.array([BOUNDS[n][2] for n in names])

    def K(self, X1, X2, p):
        """Cross-covariance, X1: (T,n1,3), X2: (T,n2,3) -> (T,n1,n2)."""
        P = dict(zip(self.names, p))
        a, b = X1[..., :, None, :], X2[..., None, :, :]
        if self.family == "LIN":
            # horizontal coordinates enter in units of 100 km (hence / 1e4)
            horiz = a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]
            return P["sb"] ** 2 + P["sx"] ** 2 * horiz / 1e4 + P["sz"] ** 2 * a[..., 2] * b[..., 2]
        d = a - b
        s2 = (d[..., 0] ** 2 + d[..., 1] ** 2) / P["ell"] ** 2
        if self.ard:
            s2 = s2 + d[..., 2] ** 2 / P["ell_z"] ** 2
        k = P["sf"] ** 2 * _base(self.family, np.sqrt(s2), P.get("alpha")) + P["sb"] ** 2
        if self.elev_lin:
            k = k + P["se"] ** 2 * a[..., 2] * b[..., 2]
        return k

    def Kdiag(self, X, p):
        """Prior variance k(x, x) for X: (T, m, 3) -> (T, m)."""
        P = dict(zip(self.names, p))
        z = X[..., 2]
        if self.family == "LIN":
            horiz = X[..., 0] ** 2 + X[..., 1] ** 2
            return P["sb"] ** 2 + P["sx"] ** 2 * horiz / 1e4 + P["sz"] ** 2 * z**2
        k = P["sf"] ** 2 + P["sb"] ** 2 + 0.0 * z
        if self.elev_lin:
            k = k + P["se"] ** 2 * z**2
        return k

    def sn(self, p):
        """Noise std sigma_n from a hyper-parameter vector."""
        return p[self.names.index("sn")]


MODELS = {
    "LIN":   SpatialModel("LIN", "Linear (Bayesian regr.)", "LIN"),
    "SE0":   SpatialModel("SE0", "SE (no elevation)", "SE", elev_lin=False),
    "SE":    SpatialModel("SE", "SE + elev.", "SE"),
    "M12":   SpatialModel("M12", "Mat\u00e9rn 1/2 + elev.", "M12"),
    "M32":   SpatialModel("M32", "Mat\u00e9rn 3/2 + elev.", "M32"),
    "M52":   SpatialModel("M52", "Mat\u00e9rn 5/2 + elev.", "M52"),
    "RQ":    SpatialModel("RQ", "RQ + elev.", "RQ"),
    "SEARD": SpatialModel("SEARD", "SE-ARD + elev.", "SE", ard=True),
    # models without elevation terms (used for temperature anomalies)
    "M12_0": SpatialModel("M12_0", "Mat\u00e9rn 1/2", "M12", elev_lin=False),
    "M32_0": SpatialModel("M32_0", "Mat\u00e9rn 3/2", "M32", elev_lin=False),
    "M52_0": SpatialModel("M52_0", "Mat\u00e9rn 5/2", "M52", elev_lin=False),
    "RQ_0":  SpatialModel("RQ_0", "RQ", "RQ", elev_lin=False),
}


# --------------------------------------------------------------------------- #
# Algorithm 2.1 (single task, faithful) and batched version
# --------------------------------------------------------------------------- #
def predict_alg21(model, p, X, y, Xs):
    """Algorithm 2.1 for one task.  X (n,3), y (n,), Xs (m,3)."""
    sn = model.sn(p)
    n = len(y)
    K = model.K(X[None], X[None], p)[0]
    Ks = model.K(X[None], Xs[None], p)[0]
    kss = model.Kdiag(Xs[None], p)[0]
    L = cholesky(K + sn**2 * np.eye(n), lower=True)
    alpha = solve_triangular(L.T, solve_triangular(L, y, lower=True), lower=False)
    fmean = Ks.T @ alpha
    v = solve_triangular(L, Ks, lower=True)
    fvar = kss - np.sum(v * v, axis=0)
    lml = -0.5 * y @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * n * np.log(TWO_PI)
    return fmean, np.maximum(fvar, 1e-12), lml


def predict_batch(model, p, Xc, yc, Xs):
    """Same equations for T tasks at once.  Returns fmean (T,m), fvar (T,m), lml (T,)."""
    sn = model.sn(p)
    T, n = yc.shape
    K = model.K(Xc, Xc, p) + sn**2 * np.eye(n)
    Ks = model.K(Xc, Xs, p)
    L = np.linalg.cholesky(K)
    z = np.linalg.solve(L, yc[..., None])
    alpha = np.linalg.solve(np.swapaxes(L, 1, 2), z)[..., 0]
    fmean = np.einsum("tnm,tn->tm", Ks, alpha)
    V = np.linalg.solve(L, Ks)
    fvar = model.Kdiag(Xs, p) - np.sum(V * V, axis=1)
    lml = (-0.5 * np.einsum("tn,tn->t", yc, alpha)
           - np.sum(np.log(np.diagonal(L, axis1=1, axis2=2)), axis=1)
           - 0.5 * n * np.log(TWO_PI))
    return fmean, np.maximum(fvar, 1e-12), lml


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def score(mean, var_y, ys):
    """Per-task metrics for Gaussian predictive distributions N(mean, var_y) of the noisy observations."""
    err = ys - mean
    nll = 0.5 * np.log(TWO_PI * var_y) + err**2 / (2 * var_y)
    return dict(
        mse=np.mean(err**2, axis=1),
        nll=np.mean(nll, axis=1),
        cover=np.mean(np.abs(err) <= 1.96 * np.sqrt(var_y), axis=1),   # 95% interval coverage
        err=err,
        std=np.sqrt(var_y),
    )


def evaluate_shared(model, p, Xc, yc, Xs, ys):
    """Metrics of one shared hyper-parameter vector p on all tasks (batched)."""
    fm, fv, lml = predict_batch(model, p, Xc, yc, Xs)
    out = score(fm, fv + model.sn(p) ** 2, ys)
    out["lml"] = lml
    return out


def evaluate_per_task(model, thetas, Xc, yc, Xs, ys):
    """Metrics with a separate hyper-parameter vector thetas[t] for every task (loop over Algorithm 2.1)."""
    T = len(yc)
    fm, fv, lml = np.empty_like(ys), np.empty_like(ys), np.empty(T)
    var_y = np.empty_like(ys)
    for t in range(T):
        fm[t], fv[t], lml[t] = predict_alg21(model, thetas[t], Xc[t], yc[t], Xs[t])
        var_y[t] = fv[t] + model.sn(thetas[t]) ** 2
    out = score(fm, var_y, ys)
    out["lml"] = lml
    return out


def evaluate_scaled(model, p, Xc, yc, Xs, ys, nu):
    """
    Task-adaptive amplitude: keep the shared shape p, re-estimate ONE variance scale s^2 per task.

    K -> s^2 K leaves the posterior mean unchanged and multiplies the predictive variance by
        s^2 = (y' K^-1 y + nu) / (n + nu),
    i.e. nu pseudo-observations of the prior guess s^2 = 1 (nu = 0 is plain maximum likelihood).
    Returns the metrics of ``score`` plus the fitted ``s2`` (T,).
    """
    fm, fv, _ = predict_batch(model, p, Xc, yc, Xs)
    sn, n = model.sn(p), yc.shape[1]
    K0 = model.K(Xc, Xc, p) + sn**2 * np.eye(n)
    q = np.einsum("tn,tn->t", yc, np.linalg.solve(K0, yc[..., None])[..., 0])
    s2 = (q + nu) / (n + nu)
    out = score(fm, s2[:, None] * (fv + sn**2), ys)
    out["s2"] = s2
    return out


# --------------------------------------------------------------------------- #
# Baselines (no GP)
# --------------------------------------------------------------------------- #
def baseline_constant(yc, ys):
    """Predict the context mean everywhere; Gaussian predictive with the sample variance * (1 + 1/n)."""
    n = yc.shape[1]
    m = yc.mean(1, keepdims=True) + 0 * ys
    v = yc.var(1, ddof=1, keepdims=True) * (1 + 1.0 / n) + 0 * ys
    return score(m, np.maximum(v, 1e-6), ys)


def baseline_idw(Xc, yc, Xs, ys, power=2.0):
    """Inverse-distance weighting on horizontal distance (distances below 1 km are clipped to 1 km)."""
    dh = np.sqrt((Xs[:, :, None, 0] - Xc[:, None, :, 0]) ** 2
                 + (Xs[:, :, None, 1] - Xc[:, None, :, 1]) ** 2)
    w = 1.0 / np.maximum(dh, 1.0) ** power
    m = np.einsum("tmn,tn->tm", w, yc) / w.sum(2)
    out = score(m, np.ones_like(m), ys)          # no predictive variance -> only MSE is meaningful
    out["nll"] = np.full(len(yc), np.nan)
    out["cover"] = np.full(len(yc), np.nan)
    return out


def baseline_ols(Xc, yc, Xs, ys, cols):
    """
    Ordinary least squares per task with design [1, z] (cols="elev") or [1, east/100, north/100, z]
    (cols="full"); Gaussian predictive distribution with variance s^2 (1 + h' (X'X)^-1 h).
    """
    def design(X):
        z, e, nn = X[..., 2], X[..., 0] / 100.0, X[..., 1] / 100.0
        cols_ = [np.ones_like(z), z] if cols == "elev" else [np.ones_like(z), e, nn, z]
        return np.stack(cols_, axis=-1)
    T, n = yc.shape
    m = np.empty_like(ys)
    v = np.empty_like(ys)
    for t in range(T):
        A, B = design(Xc[t]), design(Xs[t])
        beta = np.linalg.lstsq(A, yc[t], rcond=None)[0]
        res = yc[t] - A @ beta
        dof = max(n - A.shape[1], 1)
        s2 = max(res @ res / dof, 1e-4)
        G = np.linalg.pinv(A.T @ A)
        m[t] = B @ beta
        v[t] = s2 * (1 + np.einsum("mi,ij,mj->m", B, G, B))
    return score(m, v, ys)


# --------------------------------------------------------------------------- #
# Hyper-parameter fitting
# --------------------------------------------------------------------------- #
def _starts(model, n_starts, rng):
    """Default hyper-parameters plus (n_starts - 1) log-uniform random starts within a factor 4."""
    lo_s, hi_s = np.maximum(model.lo, model.x0 / 4.0), np.minimum(model.hi, model.x0 * 4.0)
    return [model.x0] + [np.exp(rng.uniform(np.log(lo_s), np.log(hi_s))) for _ in range(n_starts - 1)]


def fit_shared(model, Xc, yc, Xs, ys, objective="lml", n_starts=4, seed=0):
    """One theta for all tasks.  'lml': pooled log marginal likelihood of the context sets;
    'nll': mean predictive NLL of the held-out stations of the (meta-training) tasks."""
    rng = np.random.default_rng(seed)
    bounds = list(zip(np.log(model.lo), np.log(model.hi)))

    def obj(lt):
        th = np.exp(lt)
        try:
            fm, fv, lml = predict_batch(model, th, Xc, yc, Xs)
        except np.linalg.LinAlgError:
            return 1e10
        if objective == "lml":
            return -np.mean(lml)
        var = fv + model.sn(th) ** 2
        return np.mean(0.5 * np.log(TWO_PI * var) + (ys - fm) ** 2 / (2 * var))

    best = None
    for x0 in _starts(model, n_starts, rng):
        r = minimize(obj, np.log(x0), method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return np.exp(best.x)


def fit_per_task(model, X, y, n_starts=3, seed=0):
    """Type-II ML on the n context stations of a single task."""
    rng = np.random.default_rng(seed)
    bounds = list(zip(np.log(model.lo), np.log(model.hi)))
    Xb, yb = X[None], y[None]

    def obj(lt):
        th = np.exp(lt)
        n = len(y)
        K = model.K(Xb, Xb, th)[0] + model.sn(th) ** 2 * np.eye(n)
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10
        a = np.linalg.solve(L, y)
        return 0.5 * a @ a + np.sum(np.log(np.diag(L)))

    best = None
    for x0 in _starts(model, n_starts, rng):
        r = minimize(obj, np.log(x0), method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return np.exp(best.x)
