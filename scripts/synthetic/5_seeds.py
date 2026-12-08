"""
Robustness of the synthetic-task kernel ranking to the random seed (pooled-ML hyper-parameters).

Writes results/seeds.json and report/table_seeds.tex.  Needs results/raw.pkl for the
heat-map valley widths.
"""
import json
import pickle

import numpy as np

from gpthesis import gp, paths

KEYS = list(gp.KERNELS)          # order: SE, M12, M32, M52, RQ, PER, COS
SEEDS = range(5)

res = {k: [] for k in KEYS}
for s in SEEDS:
    tr = gp.make_tasks(100 + s, 300)
    te = gp.make_tasks(200 + s, 500)
    for k in KEYS:
        kern = gp.KERNELS[k]
        th, _ = gp.fit_shared(kern, tr, "lml", n_starts=4, seed=0)
        res[k].append(float(gp.evaluate_shared(te, kern, th[:-1], th[-1])["mse_y"].mean()))
    print("seed", s, {k: round(res[k][-1], 4) for k in KEYS}, flush=True)

M = np.array([res[k] for k in KEYS])                      # (kernels, seeds)
ranks = M.argsort(0).argsort(0) + 1
out = {"mse": res, "rank": {k: ranks[i].tolist() for i, k in enumerate(KEYS)}}

# Does SE beat every Matern kernel (rows 1-3) in every seed?
# Do the structured kernels PER / COS (rows 5, 6) beat SE (row 0) in every seed?
n_seeds = M.shape[1]
out["se_beats_matern_all_seeds"] = bool(all(M[0, j] < M[i, j] for i in (1, 2, 3) for j in range(n_seeds)))
out["struct_beats_se_all_seeds"] = bool(all(M[i, j] < M[0, j] for i in (5, 6) for j in range(n_seeds)))

# widths of the flat valleys (test MSE <= 0.30) in the SE heat maps of the main run
with open(paths.results("raw.pkl"), "rb") as fh:
    H = pickle.load(fh)["heat"]
ok_l = H["ells"][H["H_ell_sn"].min(1) <= 0.30]
ok_f = H["sfs"][H["H_ell_sf"].min(0) <= 0.30]
ok_n = H["sns"][H["H_ell_sn"].min(0) <= 0.30]
out["valley"] = dict(ell=[float(ok_l.min()), float(ok_l.max())],
                     sf=[float(ok_f.min()), float(ok_f.max())],
                     sn=[float(ok_n.min()), float(ok_n.max())])
with open(paths.results("seeds.json"), "w") as fh:
    json.dump(out, fh, indent=1)

NAME = {"SE": "SE", "M12": "Mat\\'ern 1/2", "M32": "Mat\\'ern 3/2", "M52": "Mat\\'ern 5/2",
        "RQ": "Rational quadratic", "PER": "Periodic", "COS": "Cosine"}
t = ["\\begin{tabular}{lccc}", "\\toprule",
     "Kernel & mean test MSE over 5 seeds & std.\\ over seeds & rank in seeds 1--5\\\\", "\\midrule"]
for i, k in enumerate(KEYS):
    t.append(f"{NAME[k]} & {M[i].mean():.3f} & {M[i].std(ddof=1):.3f} & {', '.join(str(r) for r in ranks[i])} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
with open(paths.report("table_seeds.tex"), "w") as fh:
    fh.write("\n".join(t))
print(out["se_beats_matern_all_seeds"], out["struct_beats_se_all_seeds"], out["valley"])
