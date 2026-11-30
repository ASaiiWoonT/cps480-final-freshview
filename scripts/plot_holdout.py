"""Paper figures for the frozen single-view test evaluation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_figures(summary, output):
    labels = ["Apparently fresh", "Visible spoilage"]
    matrix = np.array(summary["classifier_all"]["confusion_matrix"])
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(3.5, 2.55), layout="constrained")
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()), aspect="auto")
        ax.set(xticks=[0, 1], xticklabels=labels, yticks=[0, 1], yticklabels=labels,
               xlabel="Classifier prediction", ylabel="Source label")
        ax.tick_params(length=0)
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, str(count), ha="center", va="center", weight="bold", fontsize=12,
                    color="white" if count > matrix.max() * .55 else "#182d42")
        fig.savefig(output / "classifier_confusion.pdf", metadata={"CreationDate": None})
        plt.close(fig)

        groups = [summary["by_class"][label] for label in summary["labels"]]
        fig, ax = plt.subplots(figsize=(3.5, 2.3), layout="constrained")
        y = np.arange(len(groups))
        left = np.zeros(len(groups))
        outcomes = [
            ("Correct", [g["pipeline_correct"] for g in groups], "#236253", ""),
            ("Wrong", [g["pipeline_wrong"] for g in groups], "#98452b", "//"),
            ("Declined", [g["n"] - g["statuses"].get("success", 0) for g in groups], "#535c6c", ".."),
        ]
        for name, counts, color, hatch in outcomes:
            bars = ax.barh(y, counts, left=left, label=name, color=color, hatch=hatch,
                           edgecolor="white", linewidth=.7, height=.52)
            ax.bar_label(bars, labels=[str(n) if n else "" for n in counts], label_type="center",
                         color="white", weight="bold", fontsize=9,
                         bbox={"facecolor": color, "edgecolor": "none", "pad": 0.4})
            left += counts
        ax.set(yticks=y, yticklabels=labels, ylim=(1.6, -.6), xlabel="Held-out photos",
               xlim=(0, max(g["n"] for g in groups)))
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False,
                  columnspacing=.9, handlelength=1.0, fontsize=7.5)
        fig.savefig(output / "pipeline_outcomes.pdf", metadata={"CreationDate": None})
        plt.close(fig)
