"""Shared figure style: sized for a two-column paper, saved as PNG (dpi 200) + PDF."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as C

# Widths in inches for an IEEE-style two-column paper.
ONE_COL = 3.5
TWO_COL = 7.16

# Fixed colour + marker per model family (colour follows the entity, never its rank).
# Hues are the first slots of a colour-blind-validated categorical palette;
# markers give a second, colour-independent encoding for print.
STYLE = {
    "LogisticRegression": {"color": "#257de0", "marker": "o", "ls": "-"},
    "DecisionTree": {"color": "#f47230", "marker": "s", "ls": "-"},
    "DecisionTree (tuned)": {"color": "#f47230", "marker": "p", "ls": "--"},
    "RandomForest": {"color": "#00b894", "marker": "^", "ls": "-"},
    "RandomForest (tuned)": {"color": "#00b894", "marker": "^", "ls": "-"},
    "XGBoost": {"color": "#6a4ce2", "marker": "D", "ls": "-"},
    "XGBoost (tuned)": {"color": "#6a4ce2", "marker": "D", "ls": "-"},
    "Compact best": {"color": "#ec4647", "marker": "v", "ls": "-."},
    "Final model": {"color": "#191919", "marker": "*", "ls": ":"},
}
TEXT = "#191919"
MUTED = "#666666"
NEUTRAL = "#4a4a4a"
CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]


def style_for(name: str) -> dict:
    """Style for a model name, falling back to neutral grey."""
    return STYLE.get(name, {"color": NEUTRAL, "marker": "o", "ls": "-"})


def setup_style() -> None:
    """Global rcParams: small fonts readable in print, recessive axes and grid."""
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,  # embed TrueType fonts (editable, accepted by publishers)
    })


def save_fig(fig: plt.Figure, name: str) -> None:
    """Save as results/figures/<name>.png (dpi 200) and .pdf, then close."""
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / f"{name}.png", dpi=200)
    fig.savefig(C.FIG_DIR / f"{name}.pdf")
    plt.close(fig)
