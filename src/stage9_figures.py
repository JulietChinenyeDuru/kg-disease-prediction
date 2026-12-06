# I turn my saved results into the main paper table with statistical tests and the two main figures
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

os.makedirs("figures", exist_ok=True)

# ---------- Table: LR vs LR + knowledge, mean and SD over seeds, paired t-test ----------
pk = pd.read_csv("results/kg_features_learning_curve.csv")
hs = pd.read_csv("results/hsdn_features_learning_curve.csv")
pk["model"] = pk["model"].replace({"LR + KG features": "LR + PrimeKG"})
hs["model"] = hs["model"].replace({"LR + HSDN features": "LR + HSDN"})
allres = pd.concat([pk, hs[hs["model"] != "LR"]], ignore_index=True)

rows = []
for size, g in allres.groupby("train_size"):
    base = g[g["model"] == "LR"].set_index("seed")["top1_accuracy"]
    for model in ["LR + PrimeKG", "LR + HSDN"]:
        other = g[g["model"] == model].set_index("seed")["top1_accuracy"]
        diff = (other - base).dropna()
        p = stats.ttest_rel(other.loc[diff.index], base.loc[diff.index]).pvalue if len(diff) > 1 else np.nan
        rows.append({"train_size": size, "model": model,
                     "LR_top1_mean": round(100 * base.mean(), 2),
                     "model_top1_mean": round(100 * other.mean(), 2),
                     "model_top1_sd": round(100 * other.std(), 2) if len(other) > 1 else np.nan,
                     "difference_points": round(100 * diff.mean(), 2),
                     "n_seeds": len(diff),
                     "paired_t_p": round(p, 4) if not np.isnan(p) else np.nan})
table = pd.DataFrame(rows)
table.to_csv("results/table_main.csv", index=False)
print("Main table (top-1 accuracy, %):")
print(table.to_string(index=False))

# ---------- Figure 1: how many DDXPlus diseases each knowledge graph covers ----------
cov_p = pd.read_csv("results/kg_coverage.csv")
cov_het = pd.read_csv("results/hetionet_coverage.csv")
cov_h = pd.read_csv("results/hsdn_coverage.csv")
counts = {
    "PrimeKG": int((cov_p["coverage_%"].fillna(0) > 0).sum()),
    "Hetionet": int((cov_het["symptom_links"] > 0).sum()),
    "HSDN": int((cov_h["symptom_links"] > 0).sum()),
}
fig, ax = plt.subplots(figsize=(5, 3.5))
bars = ax.bar(list(counts), list(counts.values()), color=["#4C72B0", "#8C8C8C", "#DD8452"])
for b, v in zip(bars, counts.values()):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v}/49", ha="center", fontsize=10)
ax.set_ylim(0, 55)
ax.set_ylabel("DDXPlus diseases with symptom knowledge")
ax.set_title("Only HSDN covers the common conditions in DDXPlus", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig1_coverage.png", dpi=300)
print("\nSaved figures/fig1_coverage.png", counts)

# ---------- Figure 2: learning curve, difference from plain LR with seed range ----------
fig, ax = plt.subplots(figsize=(6, 3.8))
colours = {"LR + PrimeKG": "#4C72B0", "LR + HSDN": "#DD8452"}
for model, c in colours.items():
    t = table[table["model"] == model].sort_values("train_size")
    per_seed = []
    for size in t["train_size"]:
        g = allres[allres["train_size"] == size]
        base = g[g["model"] == "LR"].set_index("seed")["top1_accuracy"]
        oth = g[g["model"] == model].set_index("seed")["top1_accuracy"]
        d = 100 * (oth - base).dropna()
        per_seed.append((d.min(), d.max()))
    lo = [max(0, t["difference_points"].values[i] - per_seed[i][0]) for i in range(len(t))]
    hi = [max(0, per_seed[i][1] - t["difference_points"].values[i]) for i in range(len(t))]
    ax.errorbar(t["train_size"], t["difference_points"], yerr=[lo, hi], marker="o", capsize=3, color=c, label=model)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xscale("log")
ax.set_xlabel("Training patients (log scale)")
ax.set_ylabel("Top-1 accuracy change vs plain LR (points)")
ax.set_title("Adding knowledge-graph features does not improve diagnosis", fontsize=10)
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig2_learning_curve.png", dpi=300)
print("Saved figures/fig2_learning_curve.png")
