"""Figure "error-coverage curves" on the held-out sequences, one panel per model."""

import numpy as np
from common import MODELS, Results, arguments
from style import GREY, INK, MODEL_COLOUR, MODEL_NAME, TEXT_WIDTH, plt, save

from va4mr.detection import risk_coverage


def main() -> None:
    args = arguments(__doc__)
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.25))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.9, bottom=0.18, wspace=0.17)
    for ax, model in zip(axes, MODELS):
        r = Results(model)
        h = r.held_out()
        y = h.fail.to_numpy()
        colour = MODEL_COLOUR[model]
        for family, label, style in (
            ("epipolar", "epipolar check", dict(color=colour, lw=1.8)),
            ("combined", "combination", dict(color=colour, lw=1.2, ls=(0, (4, 1.5)))),
            ("input-only", "images only", dict(color=INK, lw=1.2, ls=(0, (1, 1)))),
        ):
            coverage, risk = risk_coverage(y, r.score(h, family))
            ax.plot(100 * np.asarray(coverage), 100 * np.asarray(risk), label=label, **style)
        n, k = len(y), int(y.sum())
        ideal = np.maximum(0, np.arange(1, n + 1) - (n - k)) / np.arange(1, n + 1)
        ax.plot(100 * np.arange(1, n + 1) / n, 100 * ideal, color=GREY, lw=0.9, label="ideal ranking")
        ax.axhline(100 * k / n, color=GREY, lw=0.9, ls="-.", label="random")
        ax.set(xlim=(0, 100), ylim=(0, 20), xlabel="coverage [%]", title=MODEL_NAME[model])
    axes[0].set_ylabel("failures among kept groups [%]")
    axes[1].legend(loc="upper left", handlelength=2.6, borderaxespad=0.1, labelspacing=0.3, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    save(fig, args.out, "risk_coverage")


if __name__ == "__main__":
    main()
