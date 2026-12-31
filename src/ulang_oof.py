"""Jalankan ulang protokol terkunci untuk seed 0 (5 lipatan) dan simpan probabilitas
out-of-fold setiap model, mentah dan terkalibrasi, untuk reliability diagram.
Model, hyperparameter, lipatan, dan kalibrasi identik dengan case03_eksperimen.py.
Juga menyimpan nilai SHAP XGBoost (lipatan 0) untuk dependence plot."""
import sys, time
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

csv, out = sys.argv[1], sys.argv[2]
seed = 0

def daftar_model(seed):
    return {
        "Regresi Logistik": Pipeline([("isi", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                                      ("clf", LogisticRegression(max_iter=2000, random_state=seed))]),
        "Random Forest": Pipeline([("isi", SimpleImputer(strategy="median")),
                                   ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=-1))]),
        "XGBoost": XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05, eval_metric="logloss",
                                 tree_method="hist", random_state=seed, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31, random_state=seed, n_jobs=-1, verbose=-1),
    }

df = pd.read_csv(csv)
y = df["TARGET"].to_numpy()
grup = df["kelompok_umur"].astype(str).to_numpy()
X = df.drop(columns=["TARGET", "kelompok_umur"]).select_dtypes(include="number")
print(len(df), X.shape[1], y.mean(), flush=True)
rows = []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
for fold, (tr, te) in enumerate(skf.split(X, y)):
    np.random.seed(seed)
    for nama in daftar_model(seed):
        for nama_v, m in {nama: daftar_model(seed)[nama],
                          nama + " + kalibrasi": CalibratedClassifierCV(daftar_model(seed)[nama], method="isotonic", cv=3)}.items():
            t0 = time.time()
            m.fit(X.iloc[tr], y[tr])
            p = m.predict_proba(X.iloc[te])[:, 1]
            rows.append(pd.DataFrame({"model": nama_v, "fold": fold, "baris": te, "y": y[te], "grup": grup[te], "prob": p}))
            print(f"fold {fold} {nama_v:<28} AUC {roc_auc_score(y[te], p):.4f} {time.time()-t0:.0f}s", flush=True)
            if fold == 0 and nama_v == "XGBoost":
                rng = np.random.default_rng(0)
                idx = rng.choice(te, size=2000, replace=False)
                Xs = X.iloc[idx]
                sv = m.get_booster().predict(xgb.DMatrix(Xs), pred_contribs=True)[:, :-1]
                pd.DataFrame(sv, columns=X.columns).to_csv(f"{out}/shap_values.csv", index=False)
                Xs.to_csv(f"{out}/shap_X.csv", index=False)
    pd.concat(rows).to_csv(f"{out}/oof_seed0.csv", index=False)
print("SELESAI", flush=True)
