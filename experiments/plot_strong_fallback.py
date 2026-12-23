"""Plot task-confidence cascades using measured accuracy and estimated MACs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    d=json.loads(Path("results/strong_fallback.json").read_text())
    s=d["summary"]
    colors={"uniform":"#64748b","small_generalist":"#167d69","large_generalist":"#a35418"}
    labels={"uniform":"Uniform mixture","small_generalist":"Same-size independent","large_generalist":"Larger independent"}
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for name,fb in s["fallbacks"].items():
        p=fb["policies"]["task_msp"]
        rows=p["matched_defer"]
        axes[0].plot([100*r["defer_fraction"] for r in rows],[100*r["accuracy"] for r in rows],
                    marker="o",color=colors[name],label=labels[name])
        rows=p["matched_compute"]
        # Multiple compute budgets may saturate at the same defer rate.
        rows=list({round(r["relative_macs"],6):r for r in rows}.values())
        axes[1].plot([r["relative_macs"] for r in rows],[100*r["accuracy"] for r in rows],
                    marker="o",color=colors[name],label=labels[name])
    for ax in axes:
        ax.axhline(s["base_accuracy"]*100,linestyle="--",color="black",label="No fallback")
        ax.grid(alpha=.2)
        ax.set_ylabel("End-to-end accuracy (%)")
    axes[0].set(xlabel="Examples deferred (%)",title="Matched deferral rate")
    axes[1].set(xlabel="Estimated MACs / baseline MACs",title="Matched compute budgets",xscale="log")
    handles,labels_=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels_,loc="lower center",ncol=2)
    fig.tight_layout(rect=(0,.13,1,1))
    fig.savefig("assets/strong_fallback.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    main()
