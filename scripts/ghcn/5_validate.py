"""
Numerical check of gpthesis.gp_spatial on 20 real test tasks, plus numbers quoted in the text.

For every model, Algorithm 2.1 (Cholesky) is compared with the textbook formulas using an explicit
inverse, with scipy's multivariate normal log-density and with the batched implementation.
Writes results/validation_real.json and report/table_r_validation.tex.
Needs results/real.pkl (and prints report/numbers_real.tex from 4_tables.py).
"""
import json
import pickle

import numpy as np
from scipy.stats import multivariate_normal

from gpthesis import gp_spatial as GS
from gpthesis import paths

with open(paths.results("real.pkl"), "rb") as fh:
    R = pickle.load(fh)
te = R["test_tasks"]
N_CTX, N_CHECK = 10, 20
Xc, yc, Xs = te["X"][:N_CHECK, :N_CTX], te["y"][:N_CHECK, :N_CTX], te["X"][:N_CHECK, N_CTX:]

res = {}
for key, m in GS.MODELS.items():
    th = R["theta"]["shared_lml"].get(key, m.x0 * 1.3)     # anomaly-only models: arbitrary theta
    fm, fv, lml = GS.predict_batch(m, th, Xc, yc, Xs)
    d = dict(batch=0.0, mean=0.0, var=0.0, lml=0.0, mvn=0.0)
    for t in range(N_CHECK):
        a_mean, a_var, a_lml = GS.predict_alg21(m, th, Xc[t], yc[t], Xs[t])
        K = m.K(Xc[t][None], Xc[t][None], th)[0] + m.sn(th) ** 2 * np.eye(N_CTX)
        Ks = m.K(Xc[t][None], Xs[t][None], th)[0]
        Ki = np.linalg.inv(K)
        mean2 = Ks.T @ Ki @ yc[t]
        var2 = m.Kdiag(Xs[t][None], th)[0] - np.einsum("ij,ik,kj->j", Ks, Ki, Ks)
        lml2 = -0.5 * yc[t] @ Ki @ yc[t] - 0.5 * np.linalg.slogdet(K)[1] - 5 * np.log(2 * np.pi)
        d["batch"] = max(d["batch"], np.abs(a_mean - fm[t]).max(), np.abs(a_var - fv[t]).max(),
                         abs(a_lml - lml[t]))
        d["mean"] = max(d["mean"], np.abs(a_mean - mean2).max())
        d["var"] = max(d["var"], np.abs(a_var - var2).max())
        d["lml"] = max(d["lml"], abs(a_lml - lml2))
        d["mvn"] = max(d["mvn"], abs(a_lml - multivariate_normal(np.zeros(N_CTX), K).logpdf(yc[t])))
    res[key] = d
print({k: {a: float(f"{b:.1e}") for a, b in v.items()} for k, v in res.items()})
with open(paths.results("validation_real.json"), "w") as fh:
    json.dump(res, fh)

NAME = {"LIN": "Linear", "SE0": "SE (no elev.)", "SE": "SE + elev.", "M12": "Mat\\'ern 1/2 + elev.",
        "M32": "Mat\\'ern 3/2 + elev.", "M52": "Mat\\'ern 5/2 + elev.", "RQ": "RQ + elev.",
        "SEARD": "SE-ARD + elev."}
t = ["\\begin{tabular}{lccccc}", "\\toprule",
     "Model & $|\\Delta\\bar f_*|$ & $|\\Delta\\mathbb{V}[f_*]|$ & $|\\Delta\\log p|$ (inverse) "
     "& $|\\Delta\\log p|$ (SciPy MVN) & batch vs.\\ Alg.\\ 2.1\\\\",
     "\\midrule"]
for k in NAME:
    v = res[k]
    t.append(f"{NAME[k]} & {v['mean']:.0e} & {v['var']:.0e} & {v['lml']:.0e} & {v['mvn']:.0e} & {v['batch']:.0e} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
with open(paths.report("table_r_validation.tex"), "w") as fh:
    fh.write("\n".join(t))

# ------------------------------------------------------------------ exact numbers quoted in the text
main = R["main"]
e = main["shared_lml"]["M32"]
c = main["baseline"]["Constant"]
mo = te["month"]
groups = ["North America", "Europe", "Asia", "Rest"]
print("M32 MSE by month:", [round(float(e["mse"][mo == m].mean()), 2) for m in range(12)])
print("Const MSE by month:", [round(float(c["mse"][mo == m].mean()), 2) for m in range(12)])
print("M32 MSE by group:",
      {g: (round(float(e["mse"][te["group"] == g].mean()), 2), int((te["group"] == g).sum())) for g in groups})

# error vs. horizontal distance to the nearest context station
Xc_, Xs_ = te["X"][:, :N_CTX], te["X"][:, N_CTX:]
dn = np.sqrt((Xs_[:, :, None, 0] - Xc_[:, None, :, 0]) ** 2
             + (Xs_[:, :, None, 1] - Xc_[:, None, :, 1]) ** 2).min(2)
sq = e["err"] ** 2
for lo, hi in [(0, 30), (30, 100), (100, 200), (200, 700)]:
    mk = (dn >= lo) & (dn < hi)
    print(f"dist {lo}-{hi} km: n={mk.sum()}, MSE M32 {sq[mk].mean():.2f}, "
          f"const {(c['err']**2)[mk].mean():.2f}, mean pred std {e['std'][mk].mean():.2f}")

# error vs. elevation of the test station
z = Xs_[:, :, 2]
for lo, hi in [(-1, 0.5), (0.5, 1), (1, 2), (2, 6)]:
    mk = (z >= lo) & (z < hi)
    print(f"elev {lo}..{hi} km: n={mk.sum()}, MSE M32 {sq[mk].mean():.2f}, const {(c['err']**2)[mk].mean():.2f}")

print("median dnear all:", np.median(dn).round(1),
      "| tasks: median mean-pred-std", np.median(e["std"]).round(2))
print("RQ alpha shared:", dict(zip(GS.MODELS["RQ"].names, R["theta"]["shared_lml"]["RQ"].round(2))))
print("M32 shared:", dict(zip(GS.MODELS["M32"].names, R["theta"]["shared_lml"]["M32"].round(2))))
reg = R["theta"]["regional_lml"]["M32"]
i_sn = GS.MODELS["M32"].names.index("sn")
print("regional M32 ell:", {g: round(float(v[0])) for g, v in reg.items()},
      " sn:", {g: round(float(v[i_sn]), 2) for g, v in reg.items()})
with open(paths.report("numbers_real.tex")) as fh:
    print(fh.read().replace("\\newcommand", "\n").replace("\n\n", "\n")[:1500])
