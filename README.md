# Air temperature estimation from nearby weather stations with Gaussian processes

Code for my BSc thesis *"Air Temperature Estimation Based on Data from Geographically Close
Meteorological Stations Using Gaussian Processes"* (University of Belgrade, School of Electrical
Engineering, 2026; supervisor Prof. Predrag Tadić).

The question: given the monthly mean temperature measured at a handful of weather stations in a
region, how well can we predict it at the other stations nearby, and how reliable are the
uncertainty estimates? The thesis answers it with exact Gaussian-process (GP) regression,
implemented from scratch in NumPy/SciPy following Rasmussen & Williams (2006), and evaluated in
two settings:

1. **Synthetic sine-wave tasks.** Every task is a random sine `y = A sin(x + φ) + ε` observed at 5
   points. A controlled setting for comparing covariance functions (SE, Matérn 1/2, 3/2, 5/2,
   rational quadratic, periodic, cosine) and four ways of setting the hyper-parameters: defaults,
   per-task type-II maximum likelihood, and one shared setting fitted across many tasks either by
   pooled marginal likelihood or by minimum held-out error.
2. **Real station data (GHCN-Monthly v4).** Every task is a region plus a calendar month: the 30
   stations closest to a random centre (all within 500 km) are split into 10 context stations and
   20 test stations. Inputs are local east/north coordinates (km) and elevation. The covariance has
   a horizontal stationary kernel plus a constant-mean term and a linear elevation term (lapse
   rate). The models are compared with constant, inverse-distance-weighting and OLS baselines.
   Further experiments look at the number of context stations, temperature anomalies, homogenised
   (QCF) data, regional hyper-parameters and a closed-form per-task amplitude rescaling that
   improves calibration.

## Results

All numbers below come from the scripts in this repository (GHCN-M v4 release v4.0.1.20260919)
and are the ones reported in the thesis. Reruns give identical values because all randomness is seeded.

### Study 1: synthetic sine-wave tasks (300 training, 500 test tasks, 5 points each)

![Synthetic: kernels and hyper-parameter strategies](docs/img/synthetic_strategies.png)

- **Per-task maximum likelihood hurts.** With the SE kernel, fitting hyper-parameters separately for
  each task (type-II ML on its 5 points) raises the test MSE from **0.240 to 0.392** and the NLL from
  0.38 to 10.26. With five points the marginal likelihood is nearly flat, so its maximum is close to
  arbitrary: in 58 % of tasks the noise level ends on its lower bound and the GP interpolates the noise.
- **One shared setting fitted across tasks fixes it.** Pooled marginal likelihood over the 300
  training tasks gives ℓ = 1.12, σ_f = 0.85, σ_n = 0.106 (true rms noise 0.118).
- **Kernel ranking (pooled ML).** SE 0.240 ≈ RQ 0.242 < Matérn 5/2 0.271 < Matérn 3/2 0.290 <
  Matérn 1/2 0.355. The smooth target favours the smoothest kernel. Kernels with the right structure
  do much better: periodic 0.055 (estimated period 6.26 ≈ 2π) and cosine 0.021, against a noise floor
  of 0.014. The ranking is the same under NLL and stable across 5 random seeds.

### Study 2: GHCN-Monthly v4 station temperatures (1,000 test tasks)

Each task is one region and one calendar month: 10 context stations predict 20 test stations within
500 km. Training tasks are from 1991–2005 (600), test tasks from 2006–2020 (1,000).

![GHCN: model comparison](docs/img/ghcn_models.png)

| Model | MSE (°C²) | NLL (nats) |
|---|---|---|
| Constant (context mean) | 6.278 ± 0.248 | 2.234 ± 0.028 |
| IDW | 4.290 ± 0.178 | – |
| OLS (elevation) | 4.898 ± 0.481 | 1.980 ± 0.030 |
| OLS (east, north, elevation) | 2.601 ± 0.160 | 1.767 ± 0.034 |
| Linear (Bayesian regression) | 1.976 ± 0.085 | 1.678 ± 0.018 |
| SE, no elevation | 4.215 ± 0.180 | 2.120 ± 0.020 |
| SE + elevation | 1.916 ± 0.079 | 1.643 ± 0.016 |
| Matérn 1/2 + elevation | 1.960 ± 0.082 | 1.644 ± 0.016 |
| **Matérn 3/2 + elevation** | **1.888 ± 0.078** | 1.636 ± 0.016 |
| Matérn 5/2 + elevation | 1.901 ± 0.078 | 1.640 ± 0.016 |
| RQ + elevation | 1.900 ± 0.078 | 1.639 ± 0.016 |
| SE-ARD + elevation | 2.028 ± 0.087 | **1.619 ± 0.017** |

- **Every GP beats every baseline.** Matérn 3/2 with elevation reaches an MSE of **1.89 °C²**,
  3.3× lower than the context mean (6.28).
- **Elevation matters far more than the kernel.** Without it the MSE is 4.22 (2.2× worse). The
  kernels with elevation are all within 4 % of each other, with Matérn 3/2 better than SE on 64 % of
  tasks. The fitted vertical gradient is about 5.4 °C/km (standard atmospheric lapse rate: 6.5).
- **Per-task fits are unreliable here too.** Fitting each task on its 10 stations raises the GP MSE
  from 1.9 to 2.4–2.8 and the NLL from 1.64 to 3.1–6.4.

![GHCN: calibration and task-adaptive amplitude](docs/img/ghcn_calibration.png)

- **Calibration.** With shared hyper-parameters the central intervals are too wide (std of the
  standardised error 0.91), yet the tails are heavier than Gaussian (|z| > 3 for 1.1 % of
  predictions instead of 0.27 %). Rescaling the kernel per task, k → ŝ²k with ŝ² in closed form,
  lowers the NLL from 1.636 to 1.532 (−0.10 nats, ten times the spread between kernels) and leaves the
  MSE unchanged.
- **Where errors are largest.** In winter (January 3.4 °C² vs. September 1.0), in Asia, far from the
  nearest context station and at high-elevation stations. The GP MSE falls from about 4.7 °C² with
  3 context stations to 1.0 with 40. Three further independent test sets give the same conclusions.

## Repository layout

```
gpthesis/                 the library
  gp.py                   1-D GP regression (Algorithm 2.1), kernels, sine tasks, hyper-parameter fitting
  gp_spatial.py           GP models on station networks, baselines, adaptive amplitude
  ghcn_io.py              reader for the GHCN-M v4 fixed-width .dat / .inv files
  ghcn_tasks.py           builds interpolation tasks (region + month) from GHCN-M v4
  paths.py                input / output locations (configurable through environment variables)
  plotting.py             shared Matplotlib style
scripts/
  synthetic/              study 1, run in order 1 → 5
    1_experiments.py      all synthetic experiments          → results/raw.pkl
    2_validate.py         checks against explicit inverse, SciPy and scikit-learn → results/validation.json
    3_tables.py           LaTeX tables and number macros     → report/
    4_figures.py          figures                            → figures/
    5_seeds.py            robustness of the kernel ranking to the random seed
  ghcn/                   study 2, run in order 1 → 7
    1_experiments.py      all real-data experiments          → results/real.pkl
    2_adaptive_amplitude.py           per-task variance scale → results/real2.pkl
    3_adaptive_amplitude_context.py   same, vs. number of context stations
    4_tables.py           LaTeX tables and number macros     → report/
    5_validate.py         numerical checks and numbers quoted in the text
    6_seeds.py            three further independent test sets
    7_figures.py          figures                            → figures/
Makefile                  `make synthetic`, `make ghcn`, `make data`
```

## Installation

Python 3.9 or newer.

```bash
git clone https://github.com/andjelaprodanovic/gp-temperature-interpolation.git
cd gp-temperature-interpolation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # makes `gpthesis` importable from the scripts
```

## Data: GHCN-Monthly v4

The real-data study uses the monthly mean temperature (TAVG) of the
[Global Historical Climatology Network – Monthly, version 4](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-monthly)
from NOAA NCEI, in two versions:

* **QCU**: quality-controlled, unadjusted (used for the main results)
* **QCF**: quality-controlled, homogenised (used for one comparison)

Download and extract both archives into `data/ghcn/`:

```bash
make data
# or by hand:
mkdir -p data/ghcn && cd data/ghcn
curl -LO https://www.ncei.noaa.gov/pub/data/ghcn/v4/ghcnm.tavg.latest.qcu.tar.gz
curl -LO https://www.ncei.noaa.gov/pub/data/ghcn/v4/ghcnm.tavg.latest.qcf.tar.gz
tar -xzf ghcnm.tavg.latest.qcu.tar.gz && tar -xzf ghcnm.tavg.latest.qcf.tar.gz
```

The code looks for `ghcnm.tavg.v4*.qcu.dat`, `…qcf.dat` and `…qcu.inv` anywhere below
`data/ghcn/`. To keep the data elsewhere, set `GHCN_DIR=/path/to/folder`. On the first run the
`.dat` files are parsed and cached as `.npz` in `<GHCN_DIR>/cache` (`GHCN_CACHE_DIR` overrides
this).

The thesis used release **v4.0.1.20260919**. NOAA only serves the latest release, which is
regenerated regularly, so a fresh download gives slightly different station counts and numbers
than the thesis. Only the years 1991–2020 are used. Two macros in `report/numbers_real.tex`
(`\nInv`, `\nElevBad`) are typed in for the 20260919 release and are not recomputed.

## Reproducing the results

```bash
make synthetic      # study 1 (no download needed)
make ghcn           # study 2 (needs the GHCN data)
```

or run the scripts in the order listed above, e.g. `python scripts/synthetic/1_experiments.py`.
Outputs go to `results/` (pickles / JSON), `report/` (LaTeX tables and `\newcommand` macros used
in the thesis text) and `figures/` (PDF + PNG). Set `GPTHESIS_OUT=/some/folder` to write them
somewhere else. All randomness is seeded, so reruns give identical numbers.

Most of the run time goes into the per-task hyper-parameter fits, which are thousands of small
multi-start L-BFGS-B optimisations.

## Implementation notes

* **Exact GP regression via Cholesky.** `gp.gp_predict` and `gp_spatial.predict_alg21` follow
  Algorithm 2.1 of Rasmussen & Williams line by line. `*_batch` versions do the same maths for
  many equally sized tasks at once with batched NumPy linear algebra. That vectorised path is
  what makes fitting one shared hyper-parameter vector over hundreds of tasks fast.
* **Hyper-parameters** are optimised in log space with box bounds and multi-start L-BFGS-B. Shared
  fits maximise the pooled log marginal likelihood (or minimise held-out MSE / NLL) over the
  training tasks. Per-task fits maximise the marginal likelihood of the context points of one task.
* **Spatial covariance** (`gp_spatial.SpatialModel`):
  `k(x, x') = σ_f² k₀(r) + σ_b² + σ_e² z z'`, where `r` is the horizontal distance divided by the
  length scale ℓ (optionally plus an elevation difference with its own length scale, the "ARD"
  model) and `z` is the elevation in km.
* **Adaptive amplitude.** Keeping the shared shape, one variance scale per task is estimated in
  closed form, `s² = (yᵀK⁻¹y + ν)/(n + ν)`. The posterior mean does not change and the predictive
  variance is rescaled (`gp_spatial.evaluate_scaled`).
* **Validation.** `2_validate.py` / `5_validate.py` compare the Cholesky implementation with the
  explicit-inverse formulas, `scipy.stats.multivariate_normal` and scikit-learn's
  `GaussianProcessRegressor`. The differences are at floating-point round-off level.

## References

* C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006.
* M. J. Menne, C. N. Williams, B. E. Gleason, J. J. Rennie and J. H. Lawrimore, "The Global
  Historical Climatology Network Monthly Temperature Dataset, Version 4", *Journal of Climate*
  31(24), 9835–9854, 2018. doi:10.1175/JCLI-D-18-0094.1

## License

Code: MIT (see `LICENSE`). The GHCN-M data are distributed by NOAA NCEI and are not part of this
repository.
