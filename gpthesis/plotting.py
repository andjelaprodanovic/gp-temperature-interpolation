"""Shared Matplotlib style and a helper that saves every figure as PDF + PNG."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import paths  # noqa: E402

FIG_WIDTH = 6.4  # inches, text width of the thesis

STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
    "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 130, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
}


def use_style():
    plt.rcParams.update(STYLE)


def save(fig, name, png_dpi=130):
    """Write ``figures/<name>.pdf`` and ``figures/<name>.png`` and close the figure."""
    fig.savefig(paths.figures(f"{name}.pdf"))
    fig.savefig(paths.figures(f"{name}.png"), dpi=png_dpi)
    plt.close(fig)
    print("saved", name)
