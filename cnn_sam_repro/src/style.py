"""Shared figure style matched to acmart (sigconf): Linux Libertine (falls back to a serif), 7-9pt."""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

COL_W = 3.333
TEXT_W = 7.0
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a3a29c"
INK, INK2, GRID = "#1d1d1b", "#52514e", "#e4e3df"
STATUS = {"correct": BLUE, "incorrect": ORANGE, "uncertain": GRAY}
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
CLASS_ORDER = ["apple", "backpack", "book", "bottle", "cat", "chair", "cup", "dog", "toy car", "umbrella"]
COUNTS = [3, 4, 5, 6]
INST = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def pretty(c):
    return c.replace("-", " ")


def _register_project_fonts():
    import glob
    import os
    from matplotlib import font_manager
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "fonts")
    for f in glob.glob(os.path.join(d, "LinLibertine_R*.otf")):
        font_manager.fontManager.addfont(f)


def apply():
    _register_project_fonts()
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Linux Libertine O", "Linux Libertine", "Libertinus Serif", "Times New Roman", "DejaVu Serif"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 150,
    })


def save(fig, out_dir, name):
    fig.savefig(f"{out_dir}/{name}.pdf")
    fig.savefig(f"{out_dir}/{name}.png", dpi=300)
