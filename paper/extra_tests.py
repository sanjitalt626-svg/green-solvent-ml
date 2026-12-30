"""Additional validation for the green-solvent paper. Writes JSON + figures."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from descriptors import FEATURE_NAMES, featurize_frame

from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
    cross_val_predict, cross_validate, GridSearchCV, LeaveOneGroupOut)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import balanced_accuracy_score, r2_score, mean_absolute_error
from sklearn.dummy import DummyClassifier

RS = 42
CLASS_ORDER = ["Highly Hazardous", "Hazardous", "Problematic", "Recommended"]
RANK = {k: i for i, k in enumerate(CLASS_ORDER)}
OUT = Path(__file__).resolve().parent / "results"; FIG = ROOT / "paper" / "figures"; FIG.mkdir(parents=True, exist_ok=True)

df = featurize_frame(pd.read_csv(ROOT / "data" / "solvents_chem21.csv"))
X = df[FEATURE_NAMES].values; y = df["chem21_class"].values
res = {}

def knn(): return Pipeline([("s", StandardScaler()), ("m", KNeighborsClassifier(n_neighbors=5, weights="distance"))])

# ---- 1. Expert-override ceiling -------------------------------------------
d_rank = df["chem21_default_ranking"].values
off_def = np.abs([RANK[a] - RANK[b] for a, b in zip(y, d_rank)])
res["override_ceiling"] = {
    "n_overruled": int((d_rank != y).sum()),
    "frac_overruled": float((d_rank != y).mean()),
    "default_exact_accuracy": float((off_def == 0).mean()),
    "default_within_one": float((off_def <= 1).mean()),
    "default_balanced_accuracy": float(balanced_accuracy_score(y, d_rank)),
    "override_by_true_class": {k: int(v) for k, v in
        pd.Series(y[d_rank != y]).value_counts().items()},
}

# ---- 2. Out-of-fold predictions + bootstrap CI -----------------------------
cv1 = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=RS)
y_pred = cross_val_predict(knn(), X, y, cv=cv1, n_jobs=-1)
off = np.abs([RANK[a] - RANK[b] for a, b in zip(y, y_pred)])
rng = np.random.default_rng(RS)
boot = {"exact": [], "within_one": [], "balanced": []}
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    boot["exact"].append((off[i] == 0).mean())
    boot["within_one"].append((off[i] <= 1).mean())
    try: boot["balanced"].append(balanced_accuracy_score(y[i], y_pred[i]))
    except Exception: pass
res["bootstrap_ci"] = {k: {"point": float(np.mean(v)) if k == "balanced" else None,
    "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))} for k, v in boot.items()}
res["out_of_fold"] = {"exact": float((off == 0).mean()), "within_one": float((off <= 1).mean()),
    "balanced": float(balanced_accuracy_score(y, y_pred))}

# ---- 3. Safety-critical errors ---------------------------------------------
bad = np.isin(y, ["Hazardous", "Highly Hazardous"])
res["safety_critical"] = {
    "n_hazardous_or_worse": int(bad.sum()),
    "n_called_recommended": int((y_pred[bad] == "Recommended").sum()),
    "frac_called_recommended": float((y_pred[bad] == "Recommended").mean()),
    "n_highly_hazardous_called_recommended": int((y_pred[y == "Highly Hazardous"] == "Recommended").sum()),
}

# ---- 4. Y-scrambling permutation test --------------------------------------
cvp = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RS)
obs = cross_validate(knn(), X, y, cv=cvp, scoring="balanced_accuracy", n_jobs=-1)["test_score"].mean()
null = []
for k in range(500):
    yp = np.random.default_rng(1000 + k).permutation(y)
    null.append(cross_validate(knn(), X, yp, cv=cvp, scoring="balanced_accuracy", n_jobs=-1)["test_score"].mean())
null = np.array(null)
res["y_scrambling"] = {"observed": float(obs), "null_mean": float(null.mean()),
    "null_sd": float(null.std()), "null_p95": float(np.percentile(null, 95)),
    "n_permutations": len(null), "p_value": float((null.sum() >= obs) / len(null)) if False else float(((null >= obs).sum() + 1) / (len(null) + 1))}

fig, ax = plt.subplots(figsize=(5.4, 3.2))
ax.hist(null, bins=28, color="#9ecae1", edgecolor="white")
ax.axvline(obs, color="#b2182b", lw=1.6, label=f"observed = {obs:.3f}")
ax.axvline(0.25, ls=":", c="grey", lw=1, label="chance = 0.25")
ax.set_xlabel("Balanced accuracy"); ax.set_ylabel("Permutations")
ax.set_title(f"Y-scrambling null distribution ({len(null)} label permutations)")
ax.legend(fontsize=7, frameon=False); ax.grid(alpha=.25)
fig.savefig(FIG / "fig9_y_scrambling.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# ---- 5. Nested CV (hyperparameter selection inside the loop) ----------------
inner = StratifiedKFold(5, shuffle=True, random_state=RS)
grid = GridSearchCV(knn(), {"m__n_neighbors": [3, 5, 7, 9, 11], "m__weights": ["uniform", "distance"]},
                    scoring="balanced_accuracy", cv=inner, n_jobs=-1)
nested = cross_validate(grid, X, y, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RS),
                        scoring="balanced_accuracy", n_jobs=-1)["test_score"]
res["nested_cv"] = {"balanced_accuracy": float(nested.mean()), "sd": float(nested.std())}

# ---- 6. Leave-one-family-out ------------------------------------------------
fam = df["family"].values
big = [f for f, n in pd.Series(fam).value_counts().items() if n >= 3]
mask = np.isin(fam, big)
logo = LeaveOneGroupOut()
yp_fam = cross_val_predict(knn(), X[mask], y[mask], cv=logo, groups=fam[mask], n_jobs=-1)
off_f = np.abs([RANK[a] - RANK[b] for a, b in zip(y[mask], yp_fam)])
res["leave_one_family_out"] = {
    "families_held_out": sorted(big), "n_solvents": int(mask.sum()),
    "exact": float((off_f == 0).mean()), "within_one": float((off_f <= 1).mean()),
    "balanced": float(balanced_accuracy_score(y[mask], yp_fam)),
    "random_cv_exact_same_subset": float((np.abs([RANK[a]-RANK[b] for a,b in zip(y[mask], y_pred[mask])]) == 0).mean()),
}

# ---- 7. Learning curve ------------------------------------------------------
fracs = [0.3, 0.45, 0.6, 0.75, 0.9]
curve = []
for f in fracs:
    sc = []
    for rep in range(25):
        r = np.random.default_rng(rep)
        idx = []
        for k in CLASS_ORDER:
            ids = np.where(y == k)[0]
            idx += list(r.choice(ids, max(3, int(round(len(ids) * f))), replace=False))
        idx = np.array(idx)
        try:
            s = cross_validate(knn(), X[idx], y[idx], cv=StratifiedKFold(3, shuffle=True, random_state=rep),
                               scoring="balanced_accuracy", n_jobs=-1)["test_score"].mean()
            sc.append(s)
        except Exception: pass
    curve.append({"frac": f, "n": int(len(idx)), "balanced": float(np.mean(sc)), "sd": float(np.std(sc))})
full = cross_validate(knn(), X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0),
                      scoring="balanced_accuracy", n_jobs=-1)["test_score"].mean()
curve.append({"frac": 1.0, "n": len(y), "balanced": float(full), "sd": 0.0})
res["learning_curve"] = curve

fig, ax = plt.subplots(figsize=(5.4, 3.2))
ns = [c["n"] for c in curve]; bs = [c["balanced"] for c in curve]; sd = [c["sd"] for c in curve]
ax.errorbar(ns, bs, yerr=sd, fmt="o-", color="#2166ac", capsize=3)
ax.axhline(0.25, ls=":", c="grey", lw=1)
ax.set_xlabel("Training solvents available"); ax.set_ylabel("Balanced accuracy (3-fold CV)")
ax.set_title("Learning curve: does more data help?"); ax.grid(alpha=.25)
fig.savefig(FIG / "fig10_learning_curve.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# ---- 8. Sub-score regression: per-target, and health residual analysis -------
from sklearn.model_selection import KFold
kf = KFold(5, shuffle=True, random_state=RS)
reg_out = {}
for t in ["score_safety", "score_health", "score_environment", "score_worst"]:
    yt = df[t].astype(float).values
    m = Pipeline([("s", StandardScaler()), ("m", RandomForestRegressor(n_estimators=800, random_state=RS, n_jobs=-1))])
    yh = cross_val_predict(m, X, yt, cv=kf, n_jobs=-1)
    # baseline: predict the training mean
    base_mae = float(np.mean(np.abs(yt - yt.mean())))
    reg_out[t] = {"r2": float(r2_score(yt, yh)), "mae": float(mean_absolute_error(yt, yh)),
                  "mean_baseline_mae": base_mae, "target_sd": float(yt.std(ddof=1))}
res["regression_recheck"] = reg_out

# health: are the worst errors the CMR solvents? report biggest misses
yt = df["score_health"].astype(float).values
m = Pipeline([("s", StandardScaler()), ("m", RandomForestRegressor(n_estimators=800, random_state=RS, n_jobs=-1))])
yh = cross_val_predict(m, X, yt, cv=kf, n_jobs=-1)
err = pd.DataFrame({"name": df["name"], "true": yt, "pred": yh.round(2), "err": (yh - yt).round(2),
                    "class": df["chem21_class"]}).assign(abs_err=lambda d: d.err.abs()).sort_values("abs_err", ascending=False)
res["health_worst_misses"] = err.head(10).drop(columns="abs_err").to_dict("records")

# structural near-neighbour contradiction: benzene vs cyclohexane
from rdkit import DataStructs
from descriptors import morgan_fingerprint, to_mol
fps = {n: morgan_fingerprint(to_mol(s)) for n, s in zip(df["name"], df["smiles"])}
pairs = [("Benzene", "Cyclohexane"), ("Benzene", "Toluene"), ("Chloroform", "Dichloromethane"),
         ("NMP", "Cyclohexanone"), ("Hexane", "Heptane")]
res["neighbour_pairs"] = []
for a, b in pairs:
    if a in fps and b in fps:
        ra = df.set_index("name").loc[a]; rb = df.set_index("name").loc[b]
        res["neighbour_pairs"].append({"a": a, "b": b,
            "tanimoto": float(DataStructs.TanimotoSimilarity(fps[a], fps[b])),
            "health_a": int(ra.score_health), "health_b": int(rb.score_health),
            "class_a": ra.chem21_class, "class_b": rb.chem21_class})

(OUT / "extra_tests.json").write_text(json.dumps(res, indent=2, default=str))
print(json.dumps(res, indent=2, default=str))
