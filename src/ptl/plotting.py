"""The book's figure style (blue for the technique, orange for what it is compared against)."""

import matplotlib.pyplot as plt

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"
BLUE, LIGHT_BLUE = "#2a78d6", "#8dbbee"
ORANGE, LIGHT_ORANGE = "#eb6834", "#f5b393"
WIDTH = 6.0  # inches
PCT = ([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])

STYLE = {
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": INK,
    "ytick.color": MUTED,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
}


def use_book_style():
    plt.rcParams.update(STYLE)


def clean(ax):
    """No top/right spines, light left/bottom spines, no tick marks, no grid."""
    for s in ["right", "top"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(length=0)
    return ax


def legend_on_top(ax, ncol):
    """Frameless legend in one row above the plot."""
    ax.legend(loc="lower left", frameon=False, bbox_to_anchor=(0.0, 0.99), ncol=ncol, fontsize=9)


def figure(nrows=1, ncols=1, height=3.0, **kwargs):
    """plt.subplots in the book style, with every axis already cleaned."""
    use_book_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=(WIDTH, height), **kwargs)
    for ax in getattr(axes, "flat", [axes]):
        clean(ax)
    return fig, axes
