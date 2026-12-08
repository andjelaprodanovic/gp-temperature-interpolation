"""
LaTeX tables (report/table_*.tex) and number macros (report/numbers.tex) for the synthetic study.
Needs results/raw.pkl (1_experiments.py) and results/validation.json (2_validate.py).
"""
import json
import pickle

import numpy as np

from gpthesis import gp, paths

with open(paths.results("raw.pkl"), "rb") as fh:
    R = pickle.load(fh)
with open(paths.results("validation.json")) as fh:
    V = json.load(fh)
main = R["main"]
KEYS = list(gp.KERNELS)
NAME = {"SE": "Squared exponential (SE)", "M12": "Mat\\'ern $\\nu{=}1/2$", "M32": "Mat\\'ern $\\nu{=}3/2$",
        "M52": "Mat\\'ern $\\nu{=}5/2$", "RQ": "Rational quadratic (RQ)", "PER": "Periodic", "COS": "Cosine"}
N = 500
out = []


def pm(x, digits=3):
    """'mean $\\pm$ standard error' for a LaTeX cell."""
    return f"{x.mean():.{digits}f} $\\pm$ {x.std(ddof=1)/np.sqrt(len(x)):.{digits}f}"


def write(name, lines):
    """Write report/<name>.tex."""
    with open(paths.report(f"{name}.tex"), "w") as fh:
        fh.write("\n".join(lines))


def macros(d):
    """LaTeX \\newcommand lines for a dict of name -> value."""
    return "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in d.items())


# ---- Table 1: mean MSE for the four hyper-parameter strategies ------------------------------ #
strats = ["default", "per_task", "shared_lml", "shared_mse"]
best = {s: min(KEYS, key=lambda k: main[k][s]["metrics"]["mse_y"].mean()) for s in strats}
t1 = ["\\begin{tabular}{lcccc}", "\\toprule",
      "Kernel & Default & Per-task ML-II & Shared, pooled ML & Shared, min-MSE \\\\", "\\midrule"]
for k in KEYS:
    cells = []
    for s in strats:
        c = pm(main[k][s]["metrics"]["mse_y"])
        cells.append(f"\\textbf{{{c}}}" if best[s] == k else c)
    t1.append(f"{NAME[k]} & " + " & ".join(cells) + " \\\\")
t1 += ["\\midrule", f"Noise floor $E[\\sigma^2]$ & \\multicolumn{{4}}{{c}}{{{R['floor_mse_y']:.3f}}} \\\\",
       "\\bottomrule", "\\end{tabular}"]
write("table_strategies", t1)

# ---- Table 2/3: detailed metrics for the two shared strategies ------------------------------ #
# pooled ML: full set of metrics.  min-MSE: only error metrics (only sigma_n/sigma_f is identified by an
# objective that depends on the posterior mean, so predictive variances / NLPD / coverage are not meaningful).
t = ["\\begin{tabular}{lcccccc}", "\\toprule",
     "Kernel & MSE (vs.\\ $y$) & median MSE & rel.\\ error & NLPD & 95\\% cover. & $\\log p(\\mathbf{y}|X)$ \\\\",
     "\\midrule"]
for k in KEYS:
    m = main[k]["shared_lml"]["metrics"]
    t.append(f"{NAME[k]} & {pm(m['mse_y'])} & {np.median(m['mse_y']):.3f} & {m['rel_f'].mean():.3f} & "
             f"{m['nlpd'].mean():.2f} & {100*m['cover'].mean():.1f}\\% & {m['lml'].mean():.2f} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_detail_lml", t)

t = ["\\begin{tabular}{lccc}", "\\toprule",
     "Kernel & MSE (vs.\\ $y$) & median MSE & rel.\\ error \\\\", "\\midrule"]
for k in KEYS:
    m = main[k]["shared_mse"]["metrics"]
    t.append(f"{NAME[k]} & {pm(m['mse_y'])} & {np.median(m['mse_y']):.3f} & {m['rel_f'].mean():.3f} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_detail_mse", t)

# ---- Table 4: hyper-parameters ------------------------------------------------------------- #
t = ["\\begin{tabular}{llrrrrr}", "\\toprule",
     "Kernel & Objective & $\\ell$ & $\\sigma_f$ & $\\alpha$ / $p$ & $\\sigma_n$ & $\\sigma_n/\\sigma_f$ \\\\", "\\midrule"]
for k in KEYS:
    kern = gp.KERNELS[k]
    for j, (s, sn) in enumerate([("shared_lml", "pooled ML"), ("shared_mse", "min-MSE")]):
        th = main[k][s]["theta"]
        d = dict(zip(kern.names, th[:-1]))
        ell = f"{d['ell']:.2f}" if "ell" in d else "--"
        extra = f"{d['alpha']:.1f}" if "alpha" in d else (f"{d['period']:.2f}" if "period" in d else "--")
        first = NAME[k] if j == 0 else ""
        t.append(f"{first} & {sn} & {ell} & {d['sf']:.2f} & {extra} & {th[-1]:.3f} & {th[-1]/d['sf']:.3f} \\\\")
    if k != KEYS[-1]:
        t.append("\\addlinespace[2pt]")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_hyper", t)

# ---- Table 5: paired differences to SE (min-MSE hyper-parameters) -------------------------- #
ref = main["SE"]["shared_mse"]["metrics"]["mse_y"]
t = ["\\begin{tabular}{lccc}", "\\toprule",
     "Kernel & $\\Delta$ MSE vs.\\ SE & 95\\% CI & tasks better than SE \\\\", "\\midrule"]
paired = {}
for k in KEYS:
    if k == "SE":
        continue
    d = main[k]["shared_mse"]["metrics"]["mse_y"] - ref
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(N)
    paired[k] = (m, se, (d < 0).mean())
    t.append(f"{NAME[k]} & {m:+.4f} & [{m-1.96*se:+.4f}, {m+1.96*se:+.4f}] & {100*(d<0).mean():.0f}\\% \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_paired", t)

# ---- Table 6: validation ------------------------------------------------------------------- #
t = ["\\begin{tabular}{lcccc}", "\\toprule",
     "Kernel & $|\\Delta\\bar f_*|$ & $|\\Delta\\mathbb{V}[f_*]|$ & $|\\Delta\\log p|$ (inverse) & $|\\Delta\\log p|$ (SciPy MVN) \\\\",
     "\\midrule"]
for k in KEYS:
    v = V[k]
    t.append(f"{NAME[k]} & {v['mean']:.0e} & {v['var']:.0e} & {v['lml_inv']:.0e} & {v['lml_mvn']:.0e} \\\\")
v = V["sklearn_SE"]
t.append(f"SE vs.\\ scikit-learn & {v['mean']:.0e} & {v['std']:.0e}$^\\dagger$ & {v['lml']:.0e} & -- \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_validation", t)

# ---- Table 7: noise study ------------------------------------------------------------------ #
Nz = R["noise"]


def sfof(key, which, i):
    """(sigma_n, sigma_f) of the fitted theta for noise level i."""
    th = np.array(Nz["res"][key][which][i])
    return th[-1], th[list(gp.KERNELS[key].names).index("sf")]


t = ["\\begin{tabular}{cccccc}", "\\toprule",
     "$c$ & $c\\sqrt{E[A^2]}$ & $\\sigma_n$ (SE, ML) & $\\sigma_n$ (Cos., ML) & $\\sqrt{2}\\,c$ & $\\sigma_n/\\sigma_f$ (SE, ML) \\\\",
     "\\midrule"]
for i, c in enumerate(Nz["cs"]):
    sn, sf = sfof("SE", "th_lml", i)
    t.append(f"{c:g} & {c*np.sqrt(Nz['EA2']):.3f} & {sn:.3f} & {Nz['res']['COS']['sn_lml'][i]:.3f} & "
             f"{np.sqrt(2)*c:.3f} & {sn/sf:.3f} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_noise", t)

# ---- Table 8: context-size study (numbers) ------------------------------------------------- #
C = R["ctx"]
t = ["\\begin{tabular}{l" + "r" * len(C["ns"]) + "}", "\\toprule",
     "Kernel & " + " & ".join(f"$n{{=}}{n}$" for n in C["ns"]) + " \\\\", "\\midrule"]
for k in KEYS:
    t.append(NAME[k] + " & " + " & ".join(f"{v:.3f}" if v >= 0.001 else f"{v:.1e}" for v in C["mse_f"][k]) + " \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_context", t)

# ---- number macros -------------------------------------------------------------------------- #
pt = main["SE"]["per_task"]["theta"]
mac = {
    "floorMSE": f"{R['floor_mse_y']:.3f}",
    "EAsq": f"{R['EA2']:.2f}",
    "seMSEdefault": f"{main['SE']['default']['metrics']['mse_y'].mean():.3f}",
    "seMSEpt": f"{main['SE']['per_task']['metrics']['mse_y'].mean():.3f}",
    "seMSElml": f"{main['SE']['shared_lml']['metrics']['mse_y'].mean():.3f}",
    "seMSEmse": f"{main['SE']['shared_mse']['metrics']['mse_y'].mean():.3f}",
    "seMedian": f"{np.median(main['SE']['shared_lml']['metrics']['mse_y']):.3f}",
    "cosMSElml": f"{main['COS']['shared_lml']['metrics']['mse_y'].mean():.3f}",
    "perMSEmse": f"{main['PER']['shared_mse']['metrics']['mse_y'].mean():.3f}",
    "seEll": f"{main['SE']['shared_lml']['theta'][0]:.2f}",
    "seSf": f"{main['SE']['shared_lml']['theta'][1]:.2f}",
    "seSn": f"{main['SE']['shared_lml']['theta'][2]:.3f}",
    "ptLowSn": f"{100*np.mean(pt[:, -1] <= gp.SN_LO*1.01):.0f}",
    "ptHighEll": f"{100*np.mean(pt[:, 0] >= 20*0.99):.0f}",
    "ptMedEll": f"{np.median(pt[:, 0]):.2f}",
    "ptMedSn": f"{np.median(pt[:, -1]):.3f}",
    "heatMin": f"{np.min(R['heat']['H_ell_sn']):.3f}",
}
with open(paths.report("numbers.tex"), "w") as fh:
    fh.write(macros(mac))
print(macros(mac))
print("paired:", paired)
# extra macros for the discussion
H = R["heat"]["H_ell_sn"]
prof = H.min(axis=1)
ok = R["heat"]["ells"][prof <= 0.30]
pt_m = main["SE"]["per_task"]["metrics"]["mse_y"]
sh_m = main["SE"]["shared_lml"]["metrics"]["mse_y"]
mac2 = {
    "ellLo": f"{ok.min():.2f}", "ellHi": f"{ok.max():.2f}",
    "gainDefault": f"{100*(main['SE']['default']['metrics']['mse_y'].mean()-H.min())/main['SE']['default']['metrics']['mse_y'].mean():.1f}",
    "ptShareGt": f"{100*np.mean(pt_m>1):.1f}", "shShareGt": f"{100*np.mean(sh_m>1):.1f}",
    "ptMax": f"{pt_m.max():.1f}", "shMax": f"{sh_m.max():.2f}",
    "ptCov": f"{100*main['SE']['per_task']['metrics']['cover'].mean():.0f}",
    "shCov": f"{100*main['SE']['shared_lml']['metrics']['cover'].mean():.1f}",
    "cosMSEf": f"{main['COS']['shared_lml']['metrics']['mse_f'].mean():.4f}",
    "seRelLml": f"{100*main['SE']['shared_lml']['metrics']['rel_f'].mean():.0f}",
    "cosRelLml": f"{100*main['COS']['shared_lml']['metrics']['rel_f'].mean():.1f}",
    "perPeriodLml": f"{main['PER']['shared_lml']['theta'][2]:.2f}",
    "perPeriodMse": f"{main['PER']['shared_mse']['theta'][2]:.2f}",
    "seRatioMse": f"{main['SE']['shared_mse']['theta'][2]/main['SE']['shared_mse']['theta'][1]:.3f}",
    "mOneLml": f"{main['M12']['shared_lml']['metrics']['mse_y'].mean():.3f}",
    "mThreeLml": f"{main['M32']['shared_lml']['metrics']['mse_y'].mean():.3f}",
    "mFiveLml": f"{main['M52']['shared_lml']['metrics']['mse_y'].mean():.3f}",
    "rqLml": f"{main['RQ']['shared_lml']['metrics']['mse_y'].mean():.3f}",
    "perLml": f"{main['PER']['shared_lml']['metrics']['mse_y'].mean():.3f}",
    "seMSEfLml": f"{main['SE']['shared_lml']['metrics']['mse_f'].mean():.3f}",
    "seRatioLml": f"{main['SE']['shared_lml']['theta'][2]/main['SE']['shared_lml']['theta'][1]:.3f}",
}
with open(paths.report("numbers.tex"), "a") as fh:
    fh.write("\n" + macros(mac2))
print(mac2)

