"""Common look of the report figures: Computer Modern like the text, one colour per model."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

VGGT, PI3, INK, GREY = "#0a5cff", "#e88a00", "#111111", "#6b6b6b"
PREDICTED, DISTRACTOR = "#0c9a48", "#8a2be2"  # predicted cameras (green) and the frame of the distractor image (purple)
SHADE = 0.3  # opacity of the filled camera symbols
MODEL_COLOUR = {"vggt": VGGT, "pi3": PI3}
MODEL_NAME = {"vggt": "VGGT", "pi3": r"$\pi^3$"}
MODEL_MARKER = {"vggt": "o", "pi3": "s"}
TEXT_WIDTH = 160 / 25.4  # inches, \textwidth of the report

plt.rcParams.update({
    "font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "legend.frameon": False, "axes.linewidth": 0.6, "lines.linewidth": 1.4,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e4e4e4", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})


def save(fig, folder, name: str) -> None:
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {folder / name}.pdf")
