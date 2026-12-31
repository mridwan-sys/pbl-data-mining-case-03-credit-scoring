"""Bangun angka.json (Tabel 1-3, angka teks) dari hasil terkunci, dan Gambar 2 & 5 dari
probabilitas out-of-fold seed 0 dan SHAP yang dihitung ulang dengan protokol yang sama."""
import json, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

R, W, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
for f in fm.findSystemFonts():
    if "Inter" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 8.5, "axes.edgecolor": "#8a8a8a",
                     "axes.spines.top": False, "axes.spines.right": False})
C = {"Logistic regression": "#257de0", "Random forest": "#f47230", "XGBoost": "#00b894", "LightGBM": "#f2a600"}
NAMA = {"Regresi Logistik": "Logistic regression", "Random Forest": "Random forest", "XGBoost": "XGBoost", "LightGBM": "LightGBM"}

f4 = lambda m, s: f"{m:.4f} ± {s:.4f}"
m = pd.read_csv(f"{R}/case03_terkunci/case03_mentah.csv")
g = m.groupby("model")[["pr_auc", "roc_auc", "brier", "ece"]].agg(["mean", "std"])
T = {"t1": []}
for k in ["Regresi Logistik", "Random Forest", "XGBoost", "LightGBM"]:
    for v, lab in [(k, "None"), (k + " + kalibrasi", "Isotonic")]:
        r = g.loc[v]
        T["t1"].append([NAMA[k], lab] + [f4(r[(c, "mean")], r[(c, "std")]) for c in ["pr_auc", "roc_auc", "brier", "ece"]])
mean = g.xs("mean", axis=1, level=1)
T["xgbc_roc"] = f"{mean.loc['XGBoost + kalibrasi','roc_auc']:.4f}"
T["xgbc_pr"] = f"{mean.loc['XGBoost + kalibrasi','pr_auc']:.4f}"
for key, mod in [("xgb", "XGBoost"), ("lgb", "LightGBM"), ("rf", "Random Forest")]:
    T[f"{key}_ece"] = f"{mean.loc[mod,'ece']:.4f}"
    T[f"{key}c_ece"] = f"{mean.loc[mod + ' + kalibrasi','ece']:.4f}"
T["d_pr"] = f"{mean.loc['XGBoost + kalibrasi','pr_auc'] - mean.loc['XGBoost','pr_auc']:+.4f}"

# Tabel 2
M = "XGBoost + kalibrasi"
a = pd.read_csv(f"{R}/case03_terkunci/ambang_per_lipatan.csv"); a = a[a.model == M]
k = pd.read_csv(f"{R}/case03_terkunci/keadilan_per_lipatan.csv"); k = k[k.model == M]
s = (k.groupby(["seed", "fold", "ambang"]).agg(ds=("tingkat_seleksi", lambda v: v.max() - v.min()),
                                             dt=("recall", lambda v: v.max() - v.min())).reset_index())
x = a.merge(s, on=["seed", "fold", "ambang"]).groupby("ambang").mean(numeric_only=True)
T["t2"] = []
for t, lab in [(0.10, "0.10"), (0.20, "0.20"), (0.30, "0.30"), (0.40, "0.40"), (0.50, "0.50"), (0.15, "0.15 (cost-optimal at 5:1)")]:
    r = x.loc[round(t, 2)]
    T["t2"].append([lab, f"{r.TP:,.1f}", f"{r.FP:,.1f}", f"{r.FN:,.1f}", f"{r.recall:.4f}", f"{r.presisi:.4f}",
                    f"{r.total_biaya:,.1f}", f"{r['ds']:.4f}", f"{r['dt']:.4f}"])

# Tabel 3
q = pd.read_csv(f"{R}/case03_rq1/rq1_ringkasan_angka.csv")
T["t3"] = []
for n in [500, 1000, 2000, 5000, 10000, 20000, 50000]:
    row = [f"{n:,}"]
    for mod in ["Regresi Logistik", "XGBoost", "LightGBM", "TabPFN"]:
        r = q[(q.model == mod) & (q.ukuran == n)]
        row.append(f4(r.pr_auc_mean.iloc[0], r.pr_auc_std.iloc[0]) if len(r) else "not run")
    T["t3"].append(row)
json.dump(T, open(f"{OUT}/angka.json", "w"), indent=1, ensure_ascii=False)

# ---------------- Gambar 2: reliability diagram (OOF seed 0, 100.000 aplikasi)
oof = pd.read_csv(f"{W}/oof_seed0.csv")
edges = np.linspace(0, 1, 11)
def ece(y, p):
    idx = np.digitize(p, edges[1:-1], right=True); e = 0
    for b in range(10):
        mm = idx == b
        if mm.any(): e += mm.mean() * abs(y[mm].mean() - p[mm].mean())
    return e
fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.6), dpi=300, gridspec_kw={"height_ratios": [3, 1.1]}, sharex=True)
cek = {}
for col, (var, judul) in enumerate([("", "Uncalibrated"), (" + kalibrasi", "Isotonic-calibrated")]):
    ax, hx = axes[0, col], axes[1, col]
    ax.plot([0, 0.6], [0, 0.6], color="#9a9a9a", ls="--", lw=1)
    for mk, (k_, lab) in zip(["o", "s", "^", "D"], NAMA.items()):
        d = oof[oof.model == k_ + var]
        y, p = d.y.to_numpy(), d.prob.to_numpy()
        idx = np.digitize(p, edges[1:-1], right=True)
        pts = [(p[idx == b].mean(), y[idx == b].mean(), (idx == b).sum()) for b in range(10) if (idx == b).sum() >= 50]
        px, py, _ = zip(*pts)
        e = ece(y, p); cek[(lab, judul)] = (e, pts)
        ax.plot(px, py, marker=mk, ms=4, lw=1.6, color=C[lab], label=f"{lab} (ECE {e:.4f})",
                markeredgecolor="white", markeredgewidth=0.5)
        hx.hist(p, bins=np.linspace(0, 0.6, 31), histtype="step", lw=1.3, color=C[lab])
    ax.set_title(judul, fontsize=9.5, loc="left")
    ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.6)
    ax.grid(color="#e4e4e4", lw=0.6)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    hx.set_yscale("log"); hx.set_xlabel("Predicted probability of default")
    hx.grid(axis="y", color="#e4e4e4", lw=0.6)
axes[0, 0].set_ylabel("Observed default rate")
axes[1, 0].set_ylabel("Applications\n(log scale)")
fig.text(0.01, 0.005, "Out-of-fold predictions for all 100,000 applications (first seed, five folds); ten equal-width bins, "
         "bins with fewer than 50 applications omitted; dashed line = perfect calibration.", fontsize=6.5, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(f"{OUT}/fig2.png", dpi=300); plt.close(fig)
for (lab, j), (e, pts) in cek.items():
    print(j, lab, round(e, 4), [(round(a_, 3), round(b_, 3), n_) for a_, b_, n_ in pts])
share = {k_: (oof[(oof.model == k_)].prob > 0.3).mean() for k_ in ["XGBoost", "LightGBM"]}
print("share >0.3", share)

# ---------------- Gambar 5: SHAP (XGBoost lipatan 0 seed 0, 5.000 baris, sama dengan Minggu 11)
import xgboost as xgb, shap
from sklearn.model_selection import StratifiedKFold
df = pd.read_csv(f"{W}/kredit.csv")
y = df["TARGET"].to_numpy()
X = df.drop(columns=["TARGET", "kelompok_umur"]).select_dtypes(include="number")
tr, te = next(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, y))
mdl = xgb.XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05, eval_metric="logloss",
                        tree_method="hist", random_state=0, n_jobs=-1).fit(X.iloc[tr], y[tr])
idx = np.random.default_rng(0).choice(te, size=5000, replace=False)
Xs = X.iloc[idx]
sv = mdl.get_booster().predict(xgb.DMatrix(Xs), pred_contribs=True)[:, :-1]
imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
print(imp.head(6).round(4))
ref = pd.read_csv(f"{R}/case03_minggu11/shap_kepentingan.csv").head(6)
print(ref)

fig = plt.figure(figsize=(7.0, 6.4), dpi=300)
gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1], hspace=0.42, wspace=0.32)
ax0 = fig.add_subplot(gs[0, :])
plt.sca(ax0)
shap.summary_plot(sv, Xs, max_display=15, show=False, plot_size=None, color_bar=True)
ax0.set_title("(a) SHAP values, 15 most influential attributes", fontsize=9, loc="left")
ax0.tick_params(labelsize=7.5); ax0.set_xlabel("SHAP value (impact on log-odds of default)", fontsize=8)
age = -Xs["DAYS_BIRTH"].to_numpy() / 365.25
for j, feat in enumerate(imp.index[:2]):
    ax = fig.add_subplot(gs[1, j])
    ci = list(X.columns).index(feat)
    xv = Xs[feat].to_numpy(); ok = ~np.isnan(xv)
    for msk, col, lab in [(age < 30, "#f47230", "Age < 30"), (age >= 30, "#257de0", "Age ≥ 30")]:
        mm = ok & msk
        ax.scatter(xv[mm], sv[mm, ci], s=3, alpha=0.35, color=col, lw=0, label=lab)
    ax.axhline(0, color="#9a9a9a", lw=0.8)
    ax.set_xlabel(feat, fontsize=8); ax.set_ylabel("SHAP value", fontsize=8)
    ax.set_title(f"({'bc'[j]}) Dependence on {feat}", fontsize=9, loc="left")
    ax.grid(color="#e4e4e4", lw=0.6)
    ax.legend(frameon=False, fontsize=7, markerscale=4, loc="upper right")
    print(feat, "missing share", round(1 - ok.mean(), 3))
fig.savefig(f"{OUT}/fig5.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("selesai")
