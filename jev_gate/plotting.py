"""Renders the router comparison as an actual plot, not just a markdown
table -- mean +/- std across seeds for accuracy and ECE, side by side, so
the accuracy/calibration tradeoff is visible at a glance."""

from __future__ import annotations

import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Cycles if there are ever more than 4 routers; fine for this project's scale.
_PALETTE = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b2", "#937860"]


def plot_router_comparison(results_by_router: dict[str, list], out_path: str | Path) -> Path:
    routers = list(results_by_router)
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(routers))]
    acc_mean = [statistics.mean(r.test_accuracy for r in results_by_router[name]) for name in routers]
    acc_std = [statistics.pstdev(r.test_accuracy for r in results_by_router[name]) if len(results_by_router[name]) > 1 else 0.0 for name in routers]
    ece_mean = [statistics.mean(r.ece for r in results_by_router[name]) for name in routers]
    ece_std = [statistics.pstdev(r.ece for r in results_by_router[name]) if len(results_by_router[name]) > 1 else 0.0 for name in routers]

    fig, axes = plt.subplots(1, 2, figsize=(max(8, 2 * len(routers)), 4))

    axes[0].bar(routers, acc_mean, yerr=acc_std, capsize=4, color=colors)
    axes[0].set_title("Task accuracy")
    axes[0].set_ylabel("accuracy")
    axes[0].set_ylim(0, 1.05)
    for label in axes[0].get_xticklabels():
        label.set_rotation(30)
        label.set_ha("right")

    axes[1].bar(routers, ece_mean, yerr=ece_std, capsize=4, color=colors)
    axes[1].set_title("Calibration error (ECE, lower is better)")
    axes[1].set_ylabel("ECE")
    axes[1].set_ylim(0, max(ece_mean, default=0.1) * 1.3 + 0.01)
    for label in axes[1].get_xticklabels():
        label.set_rotation(30)
        label.set_ha("right")

    fig.suptitle("Router comparison")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
