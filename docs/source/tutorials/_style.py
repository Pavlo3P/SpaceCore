"""The one plot style of the tutorial figures; the runner applies it, reader code never imports it."""
import matplotlib as mpl


def apply_style() -> None:
    """One figure size, no top/right spines, frameless legends; colours are the default C0-C2."""
    mpl.rcParams.update({
        "figure.figsize": (8, 3),
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "legend.frameon": False,
        "font.size": 10,
    })
