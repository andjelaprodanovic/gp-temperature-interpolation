"""
Gaussian-process regression following Rasmussen & Williams (2006), Section 2.2, Algorithm 2.1.

Contents
--------
* covariance functions (all stationary functions of r = x - x')
* gp_predict            : Algorithm 2.1 (Cholesky based), single data set
* gp_predict_batch      : same maths, vectorised over many tasks (used for speed)
* sine-wave task generator
* hyperparameter fitting (shared across tasks / per task) in log space
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize

TWO_PI = 2.0 * np.pi


# --------------------------------------------------------------------------- #
# Covariance functions  k(r),  r = x - x'
# --------------------------------------------------------------------------- #
def _se(r, p):                       # squared exponential, R&W eq. (4.9)
    l, sf = p
    return sf**2 * np.exp(-0.5 * (r / l) ** 2)


def _m12(r, p):                      # Matern nu=1/2 (exponential), eq. (4.14)
    l, sf = p
    return sf**2 * np.exp(-np.abs(r) / l)


def _m32(r, p):                      # Matern nu=3/2
    l, sf = p
    a = np.sqrt(3.0) * np.abs(r) / l
    return sf**2 * (1.0 + a) * np.exp(-a)


def _m52(r, p):                      # Matern nu=5/2
    l, sf = p
    a = np.sqrt(5.0) * np.abs(r) / l
    return sf**2 * (1.0 + a + a**2 / 3.0) * np.exp(-a)


def _rq(r, p):                       # rational quadratic, eq. (4.19)
    l, sf, al = p
    return sf**2 * (1.0 + 0.5 * (r / l) ** 2 / al) ** (-al)


def _per(r, p):                      # periodic (MacKay), eq. (4.31)
    l, sf, per = p
    return sf**2 * np.exp(-2.0 * np.sin(np.pi * r / per) ** 2 / l**2)


def _cos(r, p):                      # k = sf^2 cos(x-x')  <=> f = a sin x + b cos x
    (sf,) = p
    return sf**2 * np.cos(r)


class Kernel:
    """
    A stationary covariance function k(r; p) together with its parameter names,
    default values ``x0`` and box bounds ``[lo, hi]`` used by the optimiser.
    """

    def __init__(self, key, label, fn, names, x0, lo, hi):
        self.key, self.label, self.fn = key, label, fn
        self.names = list(names)
        self.x0, self.lo, self.hi = map(np.asarray, (x0, lo, hi))

    def __call__(self, r, p):
        return self.fn(r, p)

    @property
    def n_params(self):
        return len(self.names)


# noise std bounds / default (shared by all kernels)
SN_X0, SN_LO, SN_HI = 0.1, 0.005, 1.0

#                 key    label                  fn    names                      x0                  lower               upper
KERNELS = {
    "SE":  Kernel("SE",  "Squared exponential", _se,  ["ell", "sf"],             [1.0, 1.0],         [0.1, 0.05],        [20.0, 20.0]),
    "M12": Kernel("M12", r"Mat\'ern 1/2",       _m12, ["ell", "sf"],             [1.0, 1.0],         [0.1, 0.05],        [20.0, 20.0]),
    "M32": Kernel("M32", r"Mat\'ern 3/2",       _m32, ["ell", "sf"],             [1.0, 1.0],         [0.1, 0.05],        [20.0, 20.0]),
    "M52": Kernel("M52", r"Mat\'ern 5/2",       _m52, ["ell", "sf"],             [1.0, 1.0],         [0.1, 0.05],        [20.0, 20.0]),
    "RQ":  Kernel("RQ",  "Rational quadratic",  _rq,  ["ell", "sf", "alpha"],    [1.0, 1.0, 1.0],    [0.1, 0.05, 0.1],   [20.0, 20.0, 50.0]),
    "PER": Kernel("PER", "Periodic",            _per, ["ell", "sf", "period"],   [1.0, 1.0, TWO_PI], [0.1, 0.05, 1.5],   [20.0, 20.0, 15.0]),
    "COS": Kernel("COS", "Cosine",              _cos, ["sf"],                    [1.0],              [0.05],             [20.0]),
}


def full_bounds(kernel):
    """Bounds for theta = [kernel params..., sigma_n] in natural units."""
    lo = np.r_[kernel.lo, SN_LO]
    hi = np.r_[kernel.hi, SN_HI]
    return lo, hi


def full_default(kernel):
    """Default theta = [kernel params..., sigma_n]."""
    return np.r_[kernel.x0, SN_X0]


# --------------------------------------------------------------------------- #
# Algorithm 2.1
# --------------------------------------------------------------------------- #
def gp_predict(X, y, kernel, params, sigma_n, Xs):
    """
    Algorithm 2.1 of Rasmussen & Williams: predictions and log marginal likelihood
    for GP regression with Gaussian noise.

    Inputs : X  (n,)  training inputs      y (n,)  training targets
             kernel, params  covariance function and its hyperparameters
             sigma_n         noise standard deviation
             Xs (m,)         test inputs
    Returns: fmean (m,)  predictive mean           f*_bar = k*^T alpha
             fvar  (m,)  predictive variance V[f*] = k(x*,x*) - v^T v
             lml         log p(y | X)
    """
    n = len(X)
    K = kernel(X[:, None] - X[None, :], params)                  # K(X, X)
    Ks = kernel(X[:, None] - Xs[None, :], params)                # K(X, X*)   (n, m)
    kss = kernel(0.0, params)                                    # k(x*, x*) (stationary)

    L = cholesky(K + sigma_n**2 * np.eye(n), lower=True)         # L := cholesky(K + sn^2 I)
    alpha = solve_triangular(L.T, solve_triangular(L, y, lower=True), lower=False)   # alpha := L^T \ (L \ y)
    fmean = Ks.T @ alpha                                         # f*_bar := k*^T alpha
    v = solve_triangular(L, Ks, lower=True)                      # v := L \ k*
    fvar = kss - np.sum(v * v, axis=0)                           # V[f*] := k(x*,x*) - v^T v
    lml = -0.5 * y @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * n * np.log(TWO_PI)
    return fmean, np.maximum(fvar, 1e-12), lml


def gp_posterior_cov(X, kernel, params, sigma_n, Xs):
    """Full posterior covariance of f(Xs) (needed to draw posterior samples)."""
    n = len(X)
    K = kernel(X[:, None] - X[None, :], params) + sigma_n**2 * np.eye(n)
    Ks = kernel(X[:, None] - Xs[None, :], params)
    Kss = kernel(Xs[:, None] - Xs[None, :], params)
    L = cholesky(K, lower=True)
    V = solve_triangular(L, Ks, lower=True)
    return Kss - V.T @ V


def sample_gaussian(mean, cov, n_samples, rng, jitter=1e-8):
    """Draw samples from N(mean, cov) with an eigen-decomposition (robust to rank deficiency)."""
    w, U = np.linalg.eigh(0.5 * (cov + cov.T))
    w = np.clip(w, 0.0, None)
    Z = rng.standard_normal((len(mean), n_samples))
    return (mean[:, None] + (U * np.sqrt(w + jitter)) @ Z).T


# --------------------------------------------------------------------------- #
# Vectorised version (same maths, batch of T tasks with equal sizes)
# --------------------------------------------------------------------------- #
def gp_predict_batch(Xc, yc, Xs, kernel, params, sigma_n):
    """
    Algorithm 2.1 for T tasks at once (all with n context and m test points).

    Xc, yc: (T, n);  Xs: (T, m).  Returns fmean (T, m), fvar (T, m), lml (T,).
    """
    T, n = Xc.shape
    K = kernel(Xc[:, :, None] - Xc[:, None, :], params) + sigma_n**2 * np.eye(n)
    Ks = kernel(Xc[:, :, None] - Xs[:, None, :], params)
    L = np.linalg.cholesky(K)
    z = np.linalg.solve(L, yc[..., None])                        # L \ y
    alpha = np.linalg.solve(np.swapaxes(L, 1, 2), z)             # L^T \ (L \ y)
    fmean = np.einsum("tnm,tn->tm", Ks, alpha[..., 0])
    V = np.linalg.solve(L, Ks)
    fvar = kernel(0.0, params) - np.sum(V * V, axis=1)
    lml = (-0.5 * np.einsum("tn,tn->t", yc, alpha[..., 0])
           - np.sum(np.log(np.diagonal(L, axis1=1, axis2=2)), axis=1)
           - 0.5 * n * np.log(TWO_PI))
    return fmean, np.maximum(fvar, 1e-12), lml


# --------------------------------------------------------------------------- #
# Sine-wave tasks
# --------------------------------------------------------------------------- #
def make_tasks(seed, n_tasks, n_context=5, n_test=50, noise_ratio=0.1,
               x_range=(-5.0, 5.0), a_range=(0.1, 2.0)):
    """
    y = A sin(x + phi) + eps,  A~U[0.1,2], phi~U[0,pi], eps~N(0, (noise_ratio*A)^2).
    Context and test inputs are drawn uniformly on x_range.
    """
    rng = np.random.default_rng(seed)
    A = rng.uniform(*a_range, n_tasks)
    phi = rng.uniform(0.0, np.pi, n_tasks)
    sig = noise_ratio * A
    Xc = rng.uniform(*x_range, (n_tasks, n_context))
    Xt = rng.uniform(*x_range, (n_tasks, n_test))
    fc = A[:, None] * np.sin(Xc + phi[:, None])
    ft = A[:, None] * np.sin(Xt + phi[:, None])
    yc = fc + sig[:, None] * rng.standard_normal(Xc.shape)
    yt = ft + sig[:, None] * rng.standard_normal(Xt.shape)
    return dict(A=A, phi=phi, sigma=sig, Xc=Xc, yc=yc, fc=fc, Xt=Xt, yt=yt, ft=ft,
                n_context=n_context, n_test=n_test, noise_ratio=noise_ratio)


def sine_f(x, A, phi):
    """Noise-free sine task f(x) = A sin(x + phi)."""
    return A * np.sin(x + phi)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _metrics(tasks, fmean, fvar, sn):
    """Per-task metrics, arrays of shape (T,)."""
    vary = fvar + sn**2
    ey = tasks["yt"] - fmean
    ef = tasks["ft"] - fmean
    return dict(
        mse_y=np.mean(ey**2, axis=1),                                   # vs noisy targets (as in the task spec)
        mse_f=np.mean(ef**2, axis=1),                                   # vs noise-free sine
        rel_f=np.mean(ef**2, axis=1) / (0.5 * tasks["A"] ** 2),         # relative to signal power A^2/2
        nlpd=np.mean(0.5 * np.log(TWO_PI * vary) + ey**2 / (2 * vary), axis=1),
        cover=np.mean(np.abs(ey) <= 1.96 * np.sqrt(vary), axis=1),
    )


def evaluate_shared(tasks, kernel, params, sn):
    """Evaluate one shared hyperparameter setting on all tasks (vectorised)."""
    fm, fv, lml = gp_predict_batch(tasks["Xc"], tasks["yc"], tasks["Xt"], kernel, params, sn)
    out = _metrics(tasks, fm, fv, sn)
    out["lml"] = lml
    return out


def evaluate_per_task(tasks, kernel, thetas):
    """Per-task hyperparameters thetas (T, P) -> metrics (loop with the faithful Algorithm 2.1)."""
    T = len(tasks["A"])
    fm = np.empty_like(tasks["Xt"])
    fv = np.empty_like(tasks["Xt"])
    sn = thetas[:, -1][:, None]
    lml = np.empty(T)
    for t in range(T):
        p = thetas[t, :-1]
        fm[t], fv[t], lml[t] = gp_predict(tasks["Xc"][t], tasks["yc"][t], kernel, p,
                                          thetas[t, -1], tasks["Xt"][t])
    out = _metrics(tasks, fm, fv, sn)
    out["lml"] = lml
    return out


# --------------------------------------------------------------------------- #
# Hyperparameter fitting  (log-parametrisation, box bounds, multi-start L-BFGS-B)
# --------------------------------------------------------------------------- #
def _random_starts(kernel, n_starts, rng):
    """Default theta plus (n_starts - 1) log-uniform random starts for multi-start optimisation."""
    lo, hi = full_bounds(kernel)
    x0 = full_default(kernel)
    # draw random starts in a moderate box around the default, clipped to the bounds
    lo_s = np.maximum(lo, x0 / 8.0)
    hi_s = np.minimum(hi, x0 * 8.0)
    starts = [x0]
    for _ in range(n_starts - 1):
        starts.append(np.exp(rng.uniform(np.log(lo_s), np.log(hi_s))))
    return starts


def fit_shared(kernel, tasks, objective="lml", n_starts=6, seed=0):
    """
    Fit ONE hyperparameter vector theta=[kernel params, sigma_n] shared by all tasks.
    Returns (theta, best objective value).
      objective="lml": maximise the pooled log marginal likelihood  sum_t log p(y_t | X_t, theta)
      objective="mse": minimise the mean squared error of the predictive mean on the
                       held-out target points of the (meta-training) tasks.
    """
    rng = np.random.default_rng(seed)
    lo, hi = full_bounds(kernel)
    bounds = list(zip(np.log(lo), np.log(hi)))

    def obj(logth):
        th = np.exp(logth)
        try:
            fm, fv, lml = gp_predict_batch(tasks["Xc"], tasks["yc"], tasks["Xt"],
                                           kernel, th[:-1], th[-1])
        except np.linalg.LinAlgError:
            return 1e10
        if objective == "lml":
            return -np.mean(lml)
        return np.log(np.mean((tasks["yt"] - fm) ** 2))

    best = None
    for x0 in _random_starts(kernel, n_starts, rng):
        r = minimize(obj, np.log(x0), method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return np.exp(best.x), best.fun


def lml_single(X, y, kernel, th):
    """Log marginal likelihood for one data set (light-weight, used inside the optimiser)."""
    n = len(X)
    K = kernel(X[:, None] - X[None, :], th[:-1]) + th[-1] ** 2 * np.eye(n)
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return -1e10
    a = np.linalg.solve(L, y)
    return -0.5 * a @ a - np.sum(np.log(np.diag(L))) - 0.5 * n * np.log(TWO_PI)


def fit_per_task(kernel, X, y, n_starts=4, seed=0):
    """Type-II maximum likelihood on ONE task (only the context points are used)."""
    rng = np.random.default_rng(seed)
    lo, hi = full_bounds(kernel)
    bounds = list(zip(np.log(lo), np.log(hi)))
    best = None
    for x0 in _random_starts(kernel, n_starts, rng):
        r = minimize(lambda lt: -lml_single(X, y, kernel, np.exp(lt)), np.log(x0),
                     method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return np.exp(best.x)
