"""
Task-adaptive amplitude (results -> results/real2.pkl).

Keep the shared shape (ell, sn/sf, ...) fitted in 1_experiments.py and estimate ONE variance
scale s^2 per task (see gpthesis.gp_spatial.evaluate_scaled):
    s^2 = (y' K^-1 y + nu) / (n + nu),
where nu pseudo-observations pull s^2 towards 1 (nu = 0 is plain ML).
nu is chosen on the meta-training tasks only.
"""
import pickle

import numpy as np

from gpthesis import gp_spatial as GS
from gpthesis import paths

with open(paths.results("real.pkl"), "rb") as fh:
    R = pickle.load(fh)
tr, te = R["train_tasks"], R["test_tasks"]
N_CTX = 10
a = (tr["X"][:, :N_CTX], tr["y"][:, :N_CTX], tr["X"][:, N_CTX:], tr["y"][:, N_CTX:])
b = (te["X"][:, :N_CTX], te["y"][:, :N_CTX], te["X"][:, N_CTX:], te["y"][:, N_CTX:])
NUS = [0, 1, 2, 4, 8, 16, 32, 64, 1e9]          # 1e9 ~ no adaptation (s^2 = 1)

out = {}
for key in ["LIN", "SE", "M32", "SEARD"]:
    m = GS.MODELS[key]
    th = R["theta"]["shared_lml"][key]
    grid = [float(np.mean(GS.evaluate_scaled(m, th, *a, nu)["nll"])) for nu in NUS]
    nu = NUS[int(np.argmin(grid))]
    e = GS.evaluate_scaled(m, th, *b, nu)
    out[key] = dict(nu=nu, train_grid=grid, mse=e["mse"], nll=e["nll"], cover=e["cover"],
                    err=e["err"], std=e["std"], s2=e["s2"])
    base = R["main"]["shared_lml"][key]
    print(f"{key:6s} nu={nu:>5}: "
          f"NLL {base['nll'].mean():.3f} -> {e['nll'].mean():.3f} | "
          f"cover {base['cover'].mean():.3f} -> {e['cover'].mean():.3f} | "
          f"s2 median {np.median(e['s2']):.2f} [5%,95%]={np.percentile(e['s2'], [5, 95]).round(2)} | "
          f"train grid {np.round(grid, 3)}")

z = out["M32"]["err"] / out["M32"]["std"]
print("M32 scaled: z std", z.std().round(3),
      " frac |z|>2:", np.mean(np.abs(z) > 2).round(4),
      " >3:", np.mean(np.abs(z) > 3).round(4))

# does the amplitude follow season / region?
mo = te["month"]
s2 = out["M32"]["s2"]
print("median s2 by month:", [round(float(np.median(s2[mo == m])), 2) for m in range(12)])
print("median s2 by group:",
      {g: round(float(np.median(s2[te["group"] == g])), 2) for g in ["North America", "Europe", "Asia", "Rest"]})

with open(paths.results("real2.pkl"), "wb") as fh:
    pickle.dump(out, fh)
