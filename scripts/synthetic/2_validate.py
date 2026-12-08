"""
Numerical check of the GP implementation in gpthesis.gp (results -> results/validation.json).

For every kernel, Algorithm 2.1 (Cholesky) is compared with
  (a) the textbook formulas using an explicit matrix inverse,
  (b) scipy.stats.multivariate_normal for the log marginal likelihood,
  (c) the batched implementation gp_predict_batch,
and for the SE kernel with scikit-learn's GaussianProcessRegressor (hyper-parameters fixed).
Reported numbers are maximum absolute differences.
"""
import json

import numpy as np
from scipy.stats import multivariate_normal
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

from gpthesis import gp, paths

rng = np.random.default_rng(123)
tasks = gp.make_tasks(seed=7, n_tasks=200, n_context=5, n_test=50, noise_ratio=0.1)
res = {}

# (a) textbook formula with explicit inverse, (b) scipy mvn log-density, (c) sklearn, for every kernel
for key, k in gp.KERNELS.items():
    p = k.x0.copy()
    sn = 0.13
    d_mean = d_var = d_lml = d_lml_mvn = d_batch = 0.0
    for t in range(20):
        X, y, Xs = tasks["Xc"][t], tasks["yc"][t], tasks["Xt"][t]
        fm, fv, lml = gp.gp_predict(X, y, k, p, sn, Xs)
        K = k(X[:, None] - X[None, :], p)
        Ks = k(X[:, None] - Xs[None, :], p)
        Kinv = np.linalg.inv(K + sn**2 * np.eye(5))
        fm2 = Ks.T @ Kinv @ y
        fv2 = k(0.0, p) - np.einsum("ij,ik,kj->j", Ks, Kinv, Ks)
        lml2 = -0.5 * y @ Kinv @ y - 0.5 * np.linalg.slogdet(K + sn**2 * np.eye(5))[1] - 2.5 * np.log(2 * np.pi)
        lml3 = multivariate_normal(mean=np.zeros(5), cov=K + sn**2 * np.eye(5)).logpdf(y)
        d_mean = max(d_mean, np.abs(fm - fm2).max())
        d_var = max(d_var, np.abs(fv - fv2).max())
        d_lml = max(d_lml, abs(lml - lml2))
        d_lml_mvn = max(d_lml_mvn, abs(lml - lml3))
    fmb, fvb, lmlb = gp.gp_predict_batch(tasks["Xc"][:20], tasks["yc"][:20], tasks["Xt"][:20], k, p, sn)
    for t in range(20):
        fm, fv, lml = gp.gp_predict(tasks["Xc"][t], tasks["yc"][t], k, p, sn, tasks["Xt"][t])
        d_batch = max(d_batch, np.abs(fm - fmb[t]).max(), np.abs(fv - fvb[t]).max(), abs(lml - lmlb[t]))
    res[key] = dict(mean=d_mean, var=d_var, lml_inv=d_lml, lml_mvn=d_lml_mvn, batch=d_batch)

# sklearn (SE only, hyperparameters fixed, optimizer=None)
ell, sf, sn = 1.3, 0.9, 0.13
d_m = d_s = d_l = 0.0
for t in range(20):
    X, y, Xs = tasks["Xc"][t], tasks["yc"][t], tasks["Xt"][t]
    fm, fv, lml = gp.gp_predict(X, y, gp.KERNELS["SE"], [ell, sf], sn, Xs)
    skg = GaussianProcessRegressor(kernel=C(sf**2, "fixed") * RBF(ell, "fixed"), alpha=sn**2, optimizer=None)
    skg.fit(X[:, None], y)
    m, s = skg.predict(Xs[:, None], return_std=True)
    d_m = max(d_m, np.abs(fm - m).max())
    d_s = max(d_s, np.abs(np.sqrt(fv) - s).max())
    d_l = max(d_l, abs(lml - skg.log_marginal_likelihood_value_))
res["sklearn_SE"] = dict(mean=d_m, std=d_s, lml=d_l)

for k, v in res.items():
    print(k, {a: f"{b:.1e}" for a, b in v.items()})
with open(paths.results("validation.json"), "w") as fh:
    json.dump(res, fh, indent=1)
