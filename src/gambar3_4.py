import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

R, OUT = sys.argv[1], sys.argv[2]
for f in fm.findSystemFonts():
    if "Inter" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": "#8a8a8a",
                     "axes.labelcolor": "#222", "xtick.color": "#444", "ytick.color": "#444",
                     "axes.spines.top": False, "axes.spines.right": False})
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
GRID = "#e4e4e4"
M = "XGBoost + kalibrasi"
a = pd.read_csv(f"{R}/case03_terkunci/ambang_per_lipatan.csv")
k = pd.read_csv(f"{R}/case03_terkunci/keadilan_per_lipatan.csv")
x = a[a.model == M].copy()

# Figure 3: cost index per ratio (cost / minimum cost under the same ratio)
fig, ax = plt.subplots(figsize=(6.3, 3.6), dpi=300)
for (r, c, mk) in zip([2, 5, 10, 15], C, ["o", "s", "^", "D"]):
    cost = (r * x.FN + x.FP).groupby(x.ambang).mean()
    idx = cost / cost.min()
    lw = 2.4 if r == 5 else 1.6
    ax.plot(idx.index, idx.values, color=c, lw=lw, marker=mk, ms=4, label=f"FN : FP = {r} : 1",
            markeredgecolor="white", markeredgewidth=0.6)
    t = idx.idxmin()
    ax.plot([t], [1], marker=mk, ms=8, color=c, markeredgecolor="black", markeredgewidth=0.8, zorder=5)
ax.axvline(0.5, color="#555", ls="--", lw=1)
ax.text(0.505, 1.66, "conventional 0.5", fontsize=8, color="#333", va="top")
ax.set_xlim(0.03, 0.97); ax.set_ylim(0.95, 1.8)
ax.set_xlabel("Decision threshold")
ax.set_ylabel("Total cost relative to the minimum\n(1.0 = cost-optimal threshold)")
ax.grid(axis="y", color=GRID, lw=0.7)
ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
fig.text(0.01, 0.005, "XGBoost + isotonic calibration; mean of 15 folds. Outlined markers = minimum of each curve.",
         fontsize=7, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(f"{OUT}/fig3.png", dpi=300); plt.close(fig)

# Figure 4: two stacked panels, shared threshold axis (no dual y-axis)
s = (k[k.model == M].groupby(["seed", "fold", "ambang"])
     .agg(ds=("tingkat_seleksi", lambda v: v.max() - v.min()), dt=("recall", lambda v: v.max() - v.min()))
     .reset_index())
g = x.merge(s, on=["seed", "fold", "ambang"])
g = g[g.ambang <= 0.6]
agg = g.groupby("ambang")[["recall", "presisi", "ds", "dt"]].agg(["mean", "std"])
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.3, 5.0), dpi=300, sharex=True)
for ax, cols in [(a1, [("recall", "Recall", C[0], "o"), ("presisi", "Precision", C[1], "s")]),
                 (a2, [("dt", "True-positive-rate difference", C[2], "^"), ("ds", "Selection-rate difference", C[3], "D")])]:
    for col, lab, c, mk in cols:
        m, sd = agg[(col, "mean")], agg[(col, "std")]
        ax.fill_between(m.index, m - sd, m + sd, color=c, alpha=0.18, lw=0)
        ax.plot(m.index, m.values, color=c, lw=2, marker=mk, ms=4, label=lab,
                markeredgecolor="white", markeredgewidth=0.6)
    ax.axvline(0.15, color="black", ls=":", lw=1.1)
    ax.axvline(0.5, color="#555", ls="--", lw=1)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
a1.set_ylabel("Performance"); a2.set_ylabel("Gap between age groups\n(<30 minus ≥30)")
a1.text(0.155, 0.95, "cost-optimal 0.15", fontsize=8, va="top")
a1.text(0.505, 0.95, "0.5", fontsize=8, va="top", color="#333")
a1.set_ylim(0, 1.0); a2.set_ylim(0, 0.25)
a2.set_xlabel("Decision threshold")
fig.text(0.01, 0.005, "XGBoost + isotonic calibration; line = mean, band = ±1 SD over 15 folds.", fontsize=7, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(f"{OUT}/fig4.png", dpi=300); plt.close(fig)
print(agg.loc[[0.15, 0.5]].round(4))
