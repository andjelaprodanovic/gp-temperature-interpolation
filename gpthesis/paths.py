"""
Where inputs are read from and outputs are written to.

Every location can be overridden with an environment variable, so nothing is
hard-coded to one machine:

==================  ====================================  =================================
Variable            Meaning                               Default
==================  ====================================  =================================
``GHCN_DIR``        folder with the extracted GHCN-M v4   ``<repo>/data/ghcn``
                    archives (searched recursively)
``GHCN_CACHE_DIR``  parsed ``.npz`` copies of the data    ``<GHCN_DIR>/cache``
``GPTHESIS_OUT``    root for ``results/``, ``figures/``   the repository root
                    and ``report/``
==================  ====================================  =================================
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env_path(var, default):
    value = os.environ.get(var)
    return Path(value).expanduser() if value else Path(default)


GHCN_DIR = _env_path("GHCN_DIR", REPO_ROOT / "data" / "ghcn")
GHCN_CACHE_DIR = _env_path("GHCN_CACHE_DIR", GHCN_DIR / "cache")
OUT_ROOT = _env_path("GPTHESIS_OUT", REPO_ROOT)


def _in(sub, name):
    folder = OUT_ROOT / sub
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def results(name):
    """Path of an intermediate result file (pickles / JSON), e.g. ``results("raw.pkl")``."""
    return _in("results", name)


def figures(name):
    """Path of a figure file, e.g. ``figures("fig01_prior_samples.pdf")``."""
    return _in("figures", name)


def report(name):
    """Path of a generated LaTeX table / macro file, e.g. ``report("numbers.tex")``."""
    return _in("report", name)
