import numpy as np
import matplotlib.pyplot as plt


data = np.loadtxt("Performance//FPR.txt")

samples = data[:, 0]
gc_flmo = data[:, 1]
abc_sampling = data[:, 2]
lw_gcn = data[:, 3]

x = np.arange(len(samples))
bar_width = 0.25
plt.figure(figsize=(10, 6))

plt.bar(x - bar_width, gc_flmo, width=bar_width, label="Proposed STCAE-KD")
plt.bar(x, abc_sampling, width=bar_width, label="Existing ER-Depth [1]")
plt.bar(x + bar_width, lw_gcn, width=bar_width, label="Existing MLIAD [2]")

plt.xlabel("Number of Samples", fontsize=12, fontweight="bold")
plt.ylabel("False Positive Rate ", fontsize=12, fontweight="bold")
plt.title("Performance of False Positive Rate", fontsize=14, fontweight="bold")

plt.xticks(x, samples.astype(int), fontsize=10, fontweight="bold")
plt.yticks(fontsize=10, fontweight="bold")
plt.grid(axis="y", linestyle="--", alpha=0.9)

legend = plt.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=3,
    frameon=False,
    prop={"weight": "bold", "size": 10}
)
plt.tight_layout()
plt.savefig("false_positive_rate_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
