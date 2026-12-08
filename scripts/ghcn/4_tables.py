"""
LaTeX tables (report/table_r_*.tex) and number macros (report/numbers_real.tex) for the GHCN study.
Needs results/real.pkl and results/real2.pkl.
"""
import pickle

import numpy as np

from gpthesis import gp_spatial as GS
from gpthesis import paths

with open(paths.results("real.pkl"), "rb") as fh:
    R = pickle.load(fh)
with open(paths.results("real2.pkl"), "rb") as fh:
    R2 = pickle.load(fh)
main, te = R["main"], R["test_tasks"]
MAIN = ["LIN", "SE0", "SE", "M12", "M32", "M52", "RQ", "SEARD"]
TEX = {"LIN": "Linear (Bayesian regression)", "SE0": "SE, no elevation", "SE": "SE + elevation", "M12": "Mat\\'ern 1/2 + elevation",
       "M32": "Mat\\'ern 3/2 + elevation", "M52": "Mat\\'ern 5/2 + elevation", "RQ": "RQ + elevation", "SEARD": "SE-ARD + elevation"}
TEX0 = {"SE0": "SE", "M12_0": "Mat\\'ern 1/2", "M32_0": "Mat\\'ern 3/2", "M52_0": "Mat\\'ern 5/2", "RQ_0": "Rational quadratic"}
BASE = ["Constant", "IDW", "OLS (elev.)", "OLS (lat, lon, elev.)"]
N = len(te["year"])


def se(x):
    """Standard error of the mean, ignoring NaNs."""
    x = x[np.isfinite(x)]
    return x.std(ddof=1) / np.sqrt(len(x))


def pm(x, d=3):
    """'mean $\\pm$ standard error' for a LaTeX cell."""
    return f"{np.nanmean(x):.{d}f} $\\pm$ {se(x):.{d}f}"


def write(name, lines):
    """Write report/<name>.tex."""
    with open(paths.report(f"{name}.tex"), "w") as fh:
        fh.write("\n".join(lines))


def thousands(n):
    """12345 -> '12{,}345' (LaTeX thousands separator)."""
    return f"{n:,}".replace(",", "{,}")


# ---------------- main table (shared pooled ML)
rows = [(b, main["baseline"][b]) for b in BASE] + [(TEX[k], main["shared_lml"][k]) for k in MAIN]
best_mse = min(np.mean(r["mse"]) for n, r in rows[4:])
best_nll = min(np.mean(r["nll"]) for n, r in rows[4:])
t = ["\\begin{tabular}{lccccc}", "\\toprule",
     "Model & MSE ($^\\circ$C$^2$) & median MSE & RMSE ($^\\circ$C) & NLL & 95\\% cover.\\\\", "\\midrule"]
for i, (n, r) in enumerate(rows):
    mse_s = pm(r["mse"])
    nll_s = "--" if np.all(np.isnan(r["nll"])) else pm(r["nll"])
    cov_s = "--" if np.all(np.isnan(r["cover"])) else f"{100*np.nanmean(r['cover']):.1f}\\%"
    if i >= 4 and np.isclose(np.mean(r["mse"]), best_mse):
        mse_s = f"\\textbf{{{mse_s}}}"
    if i >= 4 and np.isclose(np.mean(r["nll"]), best_nll):
        nll_s = f"\\textbf{{{nll_s}}}"
    name_tex = n.replace("&", "\\&")
    t.append(f"{name_tex} & {mse_s} & {np.median(r['mse']):.3f} & {np.sqrt(np.mean(r['mse'])):.2f} & {nll_s} & {cov_s} \\\\")
    if i == 3:
        t.append("\\midrule")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_r_main", t)

# ---------------- strategies
t = ["\\begin{tabular}{lcccccc}", "\\toprule",
     " & \\multicolumn{2}{c}{Per-task ML-II} & \\multicolumn{2}{c}{Shared, pooled ML} & \\multicolumn{2}{c}{Shared, min-NLL}\\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
     "Model & MSE & NLL & MSE & NLL & MSE & NLL \\\\", "\\midrule"]
for k in MAIN:
    c = []
    for s in ("per_task", "shared_lml", "shared_nll"):
        c += [f"{np.mean(main[s][k]['mse']):.3f}", f"{np.mean(main[s][k]['nll']):.3f}"]
    t.append(f"{TEX[k]} & " + " & ".join(c) + " \\\\")
t.append("\\midrule")
for k in ("SE", "M32"):
    r = main["regional_lml"][k]
    t.append(f"{TEX[k]}, regional ML & \\multicolumn{{4}}{{c}}{{}} & {np.mean(r['mse']):.3f} & {np.mean(r['nll']):.3f} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_r_strat", t)

# ---------------- hyper-parameters (shared)
t = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
     "Model & Objective & $\\ell$ (km) & $\\sigma_f$ & $\\alpha$ / $\\ell_z$ & $\\sigma_n$ & $\\sigma_b$ & $\\sigma_e$ \\\\", "\\midrule"]
for k in MAIN:
    m = GS.MODELS[k]
    for j, (s, nm) in enumerate([("shared_lml", "pooled ML"), ("shared_nll", "min-NLL")]):
        P = dict(zip(m.names, R["theta"][s][k]))
        if k == "LIN":
            vals = ["--", f"{P['sx']:.2f}$^\\ddagger$", "--", f"{P['sn']:.2f}", f"{P['sb']:.1f}", f"{P['sz']:.2f}"]
        else:
            ex = f"{P['alpha']:.2f}" if "alpha" in P else (f"{P['ell_z']:.2f}" if "ell_z" in P else "--")
            vals = [f"{P['ell']:.0f}", f"{P['sf']:.2f}", ex, f"{P['sn']:.2f}", f"{P['sb']:.1f}", f"{P['se']:.2f}" if "se" in P else "--"]
        t.append(f"{TEX[k] if j == 0 else ''} & {nm} & " + " & ".join(vals) + " \\\\")
    t.append("\\addlinespace[2pt]")
t[-1] = "\\bottomrule"
t.append("\\end{tabular}")
write("table_r_hyper", t)

# ---------------- paired comparison against SE + elevation
ref = main["shared_lml"]["SE"]
t = ["\\begin{tabular}{lccc}", "\\toprule",
     "Model & $\\Delta$ MSE vs.\\ SE+elev.\\ [95\\% CI] & $\\Delta$ NLL vs.\\ SE+elev.\\ [95\\% CI] & tasks with lower MSE\\\\", "\\midrule"]
paired = {}
for k in MAIN:
    if k == "SE":
        continue
    d1 = main["shared_lml"][k]["mse"] - ref["mse"]
    d2 = main["shared_lml"][k]["nll"] - ref["nll"]
    m1, s1, m2, s2 = d1.mean(), se(d1), d2.mean(), se(d2)
    paired[k] = (m1, s1, m2, s2, float((d1 < 0).mean()))
    t.append(f"{TEX[k]} & {m1:+.3f} [{m1-1.96*s1:+.3f}, {m1+1.96*s1:+.3f}] & {m2:+.4f} [{m2-1.96*s2:+.4f}, {m2+1.96*s2:+.4f}] & {100*(d1<0).mean():.0f}\\% \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_r_paired", t)

# ---------------- anomalies
A = R["anom"]
t = ["\\begin{tabular}{lccccc}", "\\toprule", "Model & MSE ($^\\circ$C$^2$) & RMSE ($^\\circ$C) & NLL & 95\\% cover. & (min-NLL fit) NLL \\\\", "\\midrule"]
for b in ("Constant", "IDW"):
    r = A["baseline"][b]
    nl = "--" if np.all(np.isnan(r["nll"])) else pm(r["nll"])
    cv = "--" if np.all(np.isnan(r["cover"])) else f"{100*np.nanmean(r['cover']):.1f}\\%"
    t.append(f"{b} & {pm(r['mse'])} & {np.sqrt(np.mean(r['mse'])):.2f} & {nl} & {cv} & -- \\\\")
t.append("\\midrule")
for k in ("SE0", "M12_0", "M32_0", "M52_0", "RQ_0"):
    r = A["shared_lml"][k]
    t.append(f"{TEX0[k]} & {pm(r['mse'])} & {np.sqrt(np.mean(r['mse'])):.2f} & {pm(r['nll'])} & {100*np.mean(r['cover']):.1f}\\% & {np.mean(A['shared_nll'][k]['nll']):.3f} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_r_anom", t)

# ---------------- QCU vs QCF
F = R["qcf"]
t = ["\\begin{tabular}{lcccc}", "\\toprule", " & \\multicolumn{2}{c}{QCU (unadjusted)} & \\multicolumn{2}{c}{QCF (homogenised)}\\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", "Model & MSE & NLL & MSE & NLL \\\\", "\\midrule"]
for name, a, b in [("Constant", main["baseline"]["Constant"], F["baseline"]["Constant"]),
                   ("OLS (lat, lon, elev.)", main["baseline"]["OLS (lat, lon, elev.)"], F["baseline"]["OLS (lat, lon, elev.)"])] + \
                  [(TEX[k], main["shared_lml"][k], F["shared_lml"][k]) for k in ("LIN", "SE", "M32", "SEARD")]:
    t.append(f"{name} & {np.mean(a['mse']):.3f} & {np.mean(a['nll']):.3f} & {np.mean(b['mse']):.3f} & {np.mean(b['nll']):.3f} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_r_qcf", t)

# ---------------- context size
C = R["ctx"]
t = ["\\begin{tabular}{l" + "r" * len(C["ns"]) + "}", "\\toprule", "MSE ($^\\circ$C$^2$) & " + " & ".join(f"$n{{=}}{n}$" for n in C["ns"]) + " \\\\", "\\midrule"]
for k in ("LIN", "SE", "M32"):
    t.append(TEX[k] + " & " + " & ".join(f"{np.mean(v):.2f}" for v in C["models"][k]["mse"]) + " \\\\")
t.append("\\midrule")
for b in ("Constant", "IDW", "OLS (elev.)", "OLS (lat, lon, elev.)"):
    t.append(b + " & " + " & ".join((f"{np.mean(C['base'][b][n]['mse']):.2f}" if n in C["base"][b] else "--") for n in C["ns"]) + " \\\\")
t += ["\\midrule", "NLL & " + " & ".join("" for _ in C["ns"]) + " \\\\"]
for k in ("LIN", "SE", "M32"):
    t.append(TEX[k] + " & " + " & ".join(f"{np.mean(v):.3f}" for v in C["models"][k]["nll"]) + " \\\\")
C2 = R2["ctx_scaled"]
t.append(TEX["M32"] + ", adaptive amplitude & " + " & ".join(f"{np.mean(v):.3f}" for v in C2["nll"]) + " \\\\")
t.append("\\midrule")
for b in ("OLS (elev.)", "OLS (lat, lon, elev.)"):
    cells = []
    for n in C["ns"]:
        ok = n in C["base"][b] and np.mean(C["base"][b][n]["nll"]) < 20     # hide degenerate fits
        cells.append(f"{np.mean(C['base'][b][n]['nll']):.3f}" if ok else "--")
    t.append(b + " & " + " & ".join(cells) + " \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
write("table_r_ctx", t)


# ---------------- adaptive amplitude
tt = ["\\begin{tabular}{lccccc}", "\\toprule", "Model & $\\nu$ & NLL shared & NLL adaptive & $\\Delta$ NLL [95\\% CI] & 95\\% cover.\\\\", "\\midrule"]
adapt = {}
for k in ("LIN", "SE", "M32", "SEARD"):
    a, b = R2[k], main["shared_lml"][k]
    d = a["nll"] - b["nll"]
    adapt[k] = (d.mean(), se(d))
    tt.append(f"{TEX[k]} & {a['nu']:g} & {np.mean(b['nll']):.3f} & {np.mean(a['nll']):.3f} & {d.mean():+.3f} [{d.mean()-1.96*se(d):+.3f}, {d.mean()+1.96*se(d):+.3f}] & {100*np.mean(a['cover']):.1f}\\% \\\\")
tt += ["\\bottomrule", "\\end{tabular}"]
write("table_r_adapt", tt)

# ---------------- macros
nm = {"LIN": "lin", "SE0": "senoe", "SE": "se", "M12": "mone", "M32": "mthree", "M52": "mfive", "RQ": "rq", "SEARD": "seard"}
mac = {}
for k in MAIN:
    mac[f"rMSE{nm[k]}"] = f"{np.mean(main['shared_lml'][k]['mse']):.2f}"
    mac[f"rNLL{nm[k]}"] = f"{np.mean(main['shared_lml'][k]['nll']):.3f}"
    mac[f"rPT{nm[k]}"] = f"{np.mean(main['per_task'][k]['mse']):.2f}"
    mac[f"rPTNLL{nm[k]}"] = f"{np.mean(main['per_task'][k]['nll']):.2f}"
    mac[f"rCOV{nm[k]}"] = f"{100*np.mean(main['shared_lml'][k]['cover']):.1f}"
    mac[f"rMED{nm[k]}"] = f"{np.median(main['shared_lml'][k]['mse']):.2f}"
for b, n in [("Constant", "const"), ("IDW", "idw"), ("OLS (elev.)", "olse"), ("OLS (lat, lon, elev.)", "olsf")]:
    mac[f"rMSE{n}"] = f"{np.mean(main['baseline'][b]['mse']):.2f}"
    mac[f"rNLL{n}"] = "n/a" if np.all(np.isnan(main['baseline'][b]['nll'])) else f"{np.nanmean(main['baseline'][b]['nll']):.2f}"
q, f = R["qcu_stats"], R["adjust_stats"]
mac.update(
    # NOTE: nInv and nElevBad are typed in for release v4.0.1.20260919 (inventory size and stations
    # with the 9999 m missing-elevation code); they are not recomputed from the data.
    nInv="27{,}963", nElevBad="292",
    nUsed=thousands(R["n_stations_used"]),
    nPresent=thousands(q["n_present"]),
    nFlagged=thousands(q["n_flagged"]),
    pctFlagged=f"{100*q['n_flagged']/q['n_present']:.1f}",
    nQCFused=thousands(R["qcf_stats"]["n_used"]),
    adjMeanAbs=f"{f['mean_abs']:.2f}",
    adjChanged=f"{100*f['frac_changed']:.0f}",
    adjGtHalf=f"{100*f['frac_gt05']:.1f}",
    medRadius=f"{np.median(te['rmax']):.0f}",
    pctRadiusLtTwoHundred=f"{100*np.mean(te['rmax'] < 200):.0f}",
    pctNA=f"{100*np.mean(te['region'] == 'North America'):.0f}",
    pctEU=f"{100*np.mean(te['region'] == 'Europe'):.0f}",
    pctAS=f"{100*np.mean(te['region'] == 'Asia'):.0f}",
    nTrainTasks=str(len(R["train_tasks"]["year"])),
    nTestTasks=str(N),
)
# ratios used in the text
mac["ratioSEnoetoSE"] = f"{np.mean(main['shared_lml']['SE0']['mse'])/np.mean(main['shared_lml']['SE']['mse']):.1f}"
mac["ratioConstToMthree"] = f"{np.mean(main['baseline']['Constant']['mse'])/np.mean(main['shared_lml']['M32']['mse']):.1f}"
mac["shareWorstFive"] = f"{100*np.sort(main['shared_lml']['M32']['mse'])[-N//20:].sum()/main['shared_lml']['M32']['mse'].sum():.0f}"
mac["rRMSEmthree"] = f"{np.sqrt(np.mean(main['shared_lml']['M32']['mse'])):.2f}"
mac["rRMSEconst"] = f"{np.sqrt(np.mean(main['baseline']['Constant']['mse'])):.2f}"

for k in ("LIN", "SE", "M32", "SEARD"):
    mac[f"rNLLad{nm[k]}"] = f"{np.mean(R2[k]['nll']):.3f}"
mac["adNu"] = f"{R2['M32']['nu']:g}"
mac["adDelta"] = f"{adapt['M32'][0]:+.3f}".replace("-", "$-$")
mac["adCov"] = f"{100*np.mean(R2['M32']['cover']):.1f}"
# standardised errors z = (y - mean) / std, shared vs. adaptive amplitude
zz = main["shared_lml"]["M32"]["err"] / main["shared_lml"]["M32"]["std"]
za = R2["M32"]["err"] / R2["M32"]["std"]
mac["zStdShared"] = f"{zz.std():.2f}"
mac["zStdAdapt"] = f"{za.std():.2f}"
mac["zGtThree"] = f"{100*np.mean(np.abs(zz) > 3):.1f}"
mac["zGtTwo"] = f"{100*np.mean(np.abs(zz) > 2):.1f}"
s2 = R2["M32"]["s2"]
mac["sTwoMed"] = f"{np.median(s2):.2f}"
mac["sTwoLo"] = f"{np.percentile(s2, 5):.2f}"
mac["sTwoHi"] = f"{np.percentile(s2, 95):.1f}"
mac["sTwoJan"] = f"{np.median(s2[te['month'] == 0]):.2f}"
mac["sTwoApr"] = f"{np.median(s2[te['month'] == 3]):.2f}"
mac["sTwoEU"] = f"{np.median(s2[te['group'] == 'Europe']):.2f}"
mac["sTwoNA"] = f"{np.median(s2[te['group'] == 'North America']):.2f}"
with open(paths.report("numbers_real.tex"), "w") as fh:
    fh.write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()))
print("macros:", len(mac))
print("paired:", {k: tuple(round(x, 4) for x in v) for k, v in paired.items()})
