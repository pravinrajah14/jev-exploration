"""Create reproducible figures from the v3 JSON outputs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    out = Path("assets")
    out.mkdir(exist_ok=True)
    s = json.loads(Path("results/selective_routing.json").read_text())["summary"]
    policies = {
        "random": "Random",
        "router_calibrated": "Router confidence",
        "aligned_error_head": "Rule-alignment error",
        "task_calibrated": "Task confidence",
        "task_error_head": "Task-error head",
        "fallback_utility": "Fallback utility",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for key, label in policies.items():
        rows = s["policies"][key]["matched"]
        valid = [r for r in rows if r["risk"] is not None]
        axes[0].plot([100*r["coverage"] for r in valid], [100*r["risk"] for r in valid],
                     marker="o", label=label)
        axes[1].plot([r["experts_per_example"] for r in rows], [100*r["accuracy"] for r in rows],
                     marker="o", label=label)
    oracle = s["policies"]["oracle_utility"]["matched"]
    axes[1].plot([r["experts_per_example"] for r in oracle],
                 [100*r["accuracy"] for r in oracle], linestyle="--", color="black",
                 label="Label-aware oracle")
    axes[0].set(xlabel="Coverage (% of initial predictions kept)", ylabel="Error on kept predictions (%)",
                title="Selective risk (lower is better)")
    axes[1].set(xlabel="Effective expert executions / example", ylabel="End-to-end accuracy (%)",
                title="Fallback accuracy vs expert compute")
    for ax in axes:
        ax.grid(alpha=.2)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)
    fig.tight_layout(rect=(0, .16, 1, 1))
    fig.savefig(out / "selective_routing.png", dpi=170)
    plt.close(fig)

    sp = json.loads(Path("results/specialization.json").read_text())["summary"]
    names = ["shared_single", "task_only", "rule_supervised", "oracle_train"]
    labels = ["Shared expert", "Task only", "Rule-supervised", "Oracle train"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].bar(labels, [100*sp[n]["task_accuracy"]["mean"] for n in names],
                yerr=[100*sp[n]["task_accuracy"]["std"] for n in names], capsize=4)
    axes[0].set(ylabel="Next-token accuracy (%)", ylim=(0,100), title="Task performance")
    axes[1].bar(labels[1:], [100*sp[n]["aligned_specialization_gap"]["mean"] for n in names[1:]],
                yerr=[100*sp[n]["aligned_specialization_gap"]["std"] for n in names[1:]], capsize=4, color="#2a9d8f")
    axes[1].set(ylabel="Aligned − nonaligned accuracy (pp)", title="Functional specialization")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=20)
        ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "specialization.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
