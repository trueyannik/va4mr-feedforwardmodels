"""Figure "failure rate per scenario": overlap, added blur and distractor position, both models."""

from common import MODELS, Results, arguments, wilson
from style import GREY, MODEL_COLOUR, MODEL_MARKER, MODEL_NAME, TEXT_WIDTH, plt, save

OVERLAP = [(0.7, 1.01, r"$\geq$70"), (0.4, 0.7, "40-70"), (0.2, 0.4, "20-40"), (-1, 0.2, r"$<$20")]
DISTRACTOR = [("unrelated", "first", "unrelated\nfirst"), ("unrelated", "middle", "unrelated\nmiddle"),
              ("hard", "first", "same-room\nfirst"), ("hard", "middle", "same-room\nmiddle")]


def main() -> None:
    args = arguments(__doc__)
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.15), sharey=True, width_ratios=[1, 0.85, 1.4])
    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.215, wspace=0.09)
    for k, model in enumerate(MODELS):
        r = Results(model)
        o = r.scenario("overlap")
        overlap = [o[(o.info_overlap_min >= lo) & (o.info_overlap_min < hi)] for lo, hi, _ in OVERLAP]
        series = [
            (axes[0], range(5), [*overlap, r.scenario("isolated")]),
            (axes[1], (0, 5, 15, 30, 50), [r.blur(px) for px in (0, 5, 15, 30, 50)]),
            (axes[2], range(4), [r.distractor(kind, pos) for kind, pos, _ in DISTRACTOR]),
        ]
        for ax, x, subsets in series:
            rate = [100 * d.fail.mean() for d in subsets]
            ci = [wilson(d.fail.sum(), len(d)) for d in subsets]
            err = [[y - 100 * lo for y, (lo, _) in zip(rate, ci)], [100 * hi - y for y, (_, hi) in zip(rate, ci)]]
            xs = [v + (k - 0.5) * (1.6 if ax is axes[1] else 0.2) for v in x]
            ax.errorbar(xs, rate, yerr=err, fmt=MODEL_MARKER[model], color=MODEL_COLOUR[model], ms=4.5, elinewidth=0.9,
                        capsize=0, label=MODEL_NAME[model], zorder=3)
            ax.tick_params(axis="y", length=0 if ax is not axes[0] else 3)
            if ax is axes[1]:
                ax.plot(xs, rate, color=MODEL_COLOUR[model], lw=1, alpha=0.6)
    axes[0].set(xticks=range(5), xticklabels=[t for *_, t in OVERLAP] + ["isol."], xlabel="overlap of the worst pair [%]",
                title="Overlap", ylabel="failed groups [%]", ylim=(-3, 103))
    axes[1].set(xticks=(0, 5, 15, 30, 50), xlabel="added blur, all images [px]", title="Motion blur")
    axes[2].set(xticks=range(4), xticklabels=[t for *_, t in DISTRACTOR], title="Distractor image", xlim=(-0.4, 3.45))
    axes[2].tick_params(axis="x", labelsize=8)
    axes[0].axvline(3.5, color=GREY, lw=0.6, ls=":")
    axes[2].axvline(1.5, color=GREY, lw=0.6, ls=":")
    axes[0].legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2)
    save(fig, args.out, "failure_rates")


if __name__ == "__main__":
    main()
