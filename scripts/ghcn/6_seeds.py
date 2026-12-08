"""
Real-data robustness: three further independent sets of 1000 test tasks (seeds 13-15), with the
hyper-parameters fixed from the main study.  Writes results/seeds_real.json.  Needs results/real.pkl.
"""
import json
import pickle
import warnings

import numpy as np

from gpthesis import ghcn_tasks as GT
from gpthesis import gp_spatial as GS
from gpthesis import paths

warnings.simplefilter("ignore")


def mean_and_se(d):
    """(mean, standard error) of paired differences d."""
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


with open(paths.results("real.pkl"), "rb") as fh:
    R = pickle.load(fh)
cube, inv, _ = GT.build_cube("qcu")
samp = GT.Sampler(cube, inv)
MODELS = ("LIN", "SE0", "SE", "M12", "M32", "M52", "RQ", "SEARD")

out = {}
for seed in (13, 14, 15):
    te = samp.make_tasks(seed, 1000, range(2006, 2021), 10, 20)
    Xc, yc, Xs, ys = GT.split(te)
    r = {k: GS.evaluate_shared(GS.MODELS[k], R["theta"]["shared_lml"][k], Xc, yc, Xs, ys) for k in MODELS}
    r["Const"] = GS.baseline_constant(yc, ys)
    d = r["M32"]["mse"] - r["SE"]["mse"]
    dn = r["M32"]["nll"] - r["SE"]["nll"]
    out[seed] = dict(mse={k: float(v["mse"].mean()) for k, v in r.items()},
                     nll={k: float(v["nll"].mean()) for k, v in r.items()},
                     d_m32_se=mean_and_se(d),
                     dn_m32_se=mean_and_se(dn),
                     frac=float((d < 0).mean()))
    o = out[seed]
    print(seed, {k: round(v, 3) for k, v in o["mse"].items()},
          "| NLL M32/SE/ARD", round(o["nll"]["M32"], 3), round(o["nll"]["SE"], 3), round(o["nll"]["SEARD"], 3),
          "| M32-SE dMSE %.3f+-%.3f dNLL %.4f+-%.4f frac %.2f" % (*o["d_m32_se"], *o["dn_m32_se"], o["frac"]))

with open(paths.results("seeds_real.json"), "w") as fh:
    json.dump(out, fh, indent=1)
