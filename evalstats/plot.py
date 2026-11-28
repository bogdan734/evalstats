import argparse
import math
from collections.abc import Sequence
from pathlib import Path

from evalstats.stats import minimum_detectable_effect, required_n

DISAGREE = [(0.05, "#0891B2"), (0.10, "#8B5CF6"), (0.20, "#B08A30")]
SURFACE, INK, MUTED, GRID = "#0D0A1A", "#F5EFE6", "#A39FCB", "#221B45"


def curves(sizes: Sequence[int]) -> dict[float, list[float]]:
    """Smallest detectable accuracy difference, in points, for each share of disagreeing items."""
    return {
        share: [100 * minimum_detectable_effect(n, math.sqrt(share)) for n in sizes]
        for share, _ in DISAGREE
    }


def figure(sizes: Sequence[int], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for (share, color), points in zip(DISAGREE, curves(sizes).values(), strict=True):
        need = required_n(0.01, math.sqrt(share))
        label = f"{share:.0%} of items disagree: {need:,} items for one point"
        ax.plot(sizes, points, color=color, linewidth=2, label=label, zorder=3)
        ax.plot([need], [1.0], "o", color=color, markersize=7, zorder=4)
    ax.axhline(1.0, color=MUTED, linewidth=0.8, linestyle="--", zorder=2)
    ax.text(sizes[0], 1.15, "a one-point gain", color=MUTED, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([100, 300, 1000, 3000, 10000], ["100", "300", "1,000", "3,000", "10,000"])
    ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlabel("items in the eval set", color=MUTED)
    ax.set_ylabel("smallest difference you can trust (points)", color=MUTED)
    ax.tick_params(colors=MUTED, length=0, which="both")
    ax.grid(color=GRID, linewidth=0.8, which="major", zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evalstats.plot", description="Draw the how-many-items chart."
    )
    parser.add_argument("--out", type=Path, default=Path("assets/how_many_items.png"))
    args = parser.parse_args(argv)
    sizes = [round(50 * 1.25**k) for k in range(29)]  # 50 to about 25,000
    figure(sizes, args.out)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
