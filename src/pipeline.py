"""
pipeline.py
===========
The research pipeline for "Machine Learning Screening of Green Industrial
Solvents Using Molecular Descriptors".

Run end-to-end:

    python src/build_dataset.py      # writes data/solvents_chem21.csv
    python src/pipeline.py           # trains, evaluates, writes models/ + results/

What it does
------------
1. Loads the CHEM21 solvent dataset and computes RDKit molecular descriptors.
2. Exploratory analysis: class balance, descriptor correlations, PCA.
3. Task A (classification): predict the CHEM21 greenness class
   (Recommended / Problematic / Hazardous / Highly Hazardous) from descriptors.
4. Task B (regression): predict the CHEM21 Safety, Health and Environment
   sub-scores, and the worst-of-three score, from descriptors.
5. Model comparison under repeated stratified cross-validation, honest
   out-of-fold reporting, permutation importance, and an applicability-domain
   check based on Morgan-fingerprint similarity.
6. Persists the fitted pipelines to models/ for the Streamlit app.

IMPORTANT LIMITATION
--------------------
The labelled set is 76 solvents. That is the entire CHEM21 guide, not a sample
of a large corpus, and it is small for machine learning. Every score in
results/metrics.json is a cross-validated estimate with a wide confidence
interval, and the per-class scores for "Highly Hazardous" (n=8) are especially
unstable. Treat the models as a hypothesis-generating screen that ranks
candidate solvents for expert review, not as a replacement for the CHEM21
assessment itself.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import DataStructs
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_val_predict,
    cross_validate,
    KFold,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from descriptors import (  # noqa: E402
    FEATURE_NAMES,
    featurize_frame,
    morgan_fingerprint,
    to_mol,
)

DATA = ROOT / "data" / "solvents_chem21.csv"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

RANDOM_STATE = 42
CLASS_ORDER = ["Highly Hazardous", "Hazardous", "Problematic", "Recommended"]
REGRESSION_TARGETS = ["score_safety", "score_health", "score_environment", "score_worst"]

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    }
)


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def load_dataset(path: Path = DATA) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Run `python src/build_dataset.py` first."
        )
    df = pd.read_csv(path)
    df = featurize_frame(df, smiles_col="smiles")
    dropped = df.attrs.get("dropped", [])
    if dropped:
        print(f"  WARNING: dropped {len(dropped)} unparseable SMILES: {dropped}")
    print(f"  Loaded {len(df)} solvents x {len(FEATURE_NAMES)} descriptors")
    return df


# --------------------------------------------------------------------------
# 2. Exploratory analysis
# --------------------------------------------------------------------------
def explore(df: pd.DataFrame) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    X = df[FEATURE_NAMES]

    # Class balance
    fig, ax = plt.subplots(figsize=(5.5, 3))
    counts = df["chem21_class"].value_counts().reindex(CLASS_ORDER)
    colors = ["#b2182b", "#ef8a62", "#f7d08a", "#4d9221"]
    ax.barh(counts.index, counts.values, color=colors)
    for y, v in enumerate(counts.values):
        ax.text(v + 0.4, y, str(v), va="center", fontsize=9)
    ax.set_xlabel("Number of solvents")
    ax.set_title("CHEM21 greenness classes in the dataset (n=%d)" % len(df))
    fig.savefig(RESULTS / "fig1_class_balance.png")
    plt.close(fig)

    # Descriptor correlation heatmap
    corr = X.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.columns, fontsize=6)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Pearson r")
    ax.set_title("Descriptor correlation matrix")
    fig.savefig(RESULTS / "fig2_descriptor_correlation.png")
    plt.close(fig)

    # PCA of descriptor space
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=min(10, Xs.shape[1]), random_state=RANDOM_STATE)
    pcs = pca.fit_transform(Xs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cmap = dict(zip(CLASS_ORDER, colors))
    for klass in CLASS_ORDER:
        m = (df["chem21_class"] == klass).values
        axes[0].scatter(
            pcs[m, 0], pcs[m, 1], s=42, alpha=0.85, label=klass,
            color=cmap[klass], edgecolor="white", linewidth=0.6,
        )
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} variance)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} variance)")
    axes[0].set_title("Solvent descriptor space (PCA)")
    axes[0].legend(fontsize=7, frameon=False)

    axes[1].plot(
        range(1, len(pca.explained_variance_ratio_) + 1),
        np.cumsum(pca.explained_variance_ratio_), "o-", color="#2166ac",
    )
    axes[1].axhline(0.9, ls="--", c="grey", lw=1)
    axes[1].set_xlabel("Number of principal components")
    axes[1].set_ylabel("Cumulative explained variance")
    axes[1].set_title("PCA scree")
    axes[1].set_ylim(0, 1.02)
    fig.savefig(RESULTS / "fig3_pca.png")
    plt.close(fig)
    print(f"  PC1+PC2 explain {pca.explained_variance_ratio_[:2].sum():.1%} of variance")


# --------------------------------------------------------------------------
# 3. Task A - classification
# --------------------------------------------------------------------------
def candidate_classifiers() -> dict[str, Pipeline]:
    """Models are wrapped with scaling; trees ignore it harmlessly."""
    def pipe(est):
        return Pipeline([("scale", StandardScaler()), ("model", est)])

    return {
        "Baseline (most frequent)": pipe(DummyClassifier(strategy="most_frequent")),
        "Logistic Regression": pipe(
            LogisticRegression(
                max_iter=5000, C=1.0, class_weight="balanced",
                random_state=RANDOM_STATE,
            )
        ),
        "k-Nearest Neighbours": pipe(KNeighborsClassifier(n_neighbors=5, weights="distance")),
        # Probabilities come from a calibration wrapper rather than SVC's own
        # `probability=True`, which is deprecated in scikit-learn >= 1.9.
        "SVM (RBF)": pipe(
            CalibratedClassifierCV(
                SVC(C=10, gamma="scale", class_weight="balanced",
                    random_state=RANDOM_STATE),
                ensemble=False, cv=3,
            )
        ),
        "Random Forest": pipe(
            RandomForestClassifier(
                n_estimators=800, min_samples_leaf=1, class_weight="balanced_subsample",
                random_state=RANDOM_STATE, n_jobs=-1,
            )
        ),
        "Extra Trees": pipe(
            ExtraTreesClassifier(
                n_estimators=800, min_samples_leaf=1, class_weight="balanced",
                random_state=RANDOM_STATE, n_jobs=-1,
            )
        ),
        "Gradient Boosting": pipe(
            GradientBoostingClassifier(random_state=RANDOM_STATE)
        ),
    }


def compare_classifiers(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    X, y = df[FEATURE_NAMES], df["chem21_class"]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=6, random_state=RANDOM_STATE)

    rows = []
    for name, model in candidate_classifiers().items():
        scores = cross_validate(
            model, X, y, cv=cv,
            scoring=["balanced_accuracy", "accuracy", "f1_macro"],
            n_jobs=-1,
        )
        rows.append(
            {
                "model": name,
                "balanced_accuracy": scores["test_balanced_accuracy"].mean(),
                "balanced_accuracy_sd": scores["test_balanced_accuracy"].std(),
                "accuracy": scores["test_accuracy"].mean(),
                "f1_macro": scores["test_f1_macro"].mean(),
                "f1_macro_sd": scores["test_f1_macro"].std(),
            }
        )
        print(
            f"    {name:28s} balanced acc = "
            f"{rows[-1]['balanced_accuracy']:.3f} +/- {rows[-1]['balanced_accuracy_sd']:.3f}"
        )

    res = pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False)
    res.to_csv(RESULTS / "model_comparison_classification.csv", index=False)

    real = res[res.model != "Baseline (most frequent)"]
    best = real.iloc[0]["model"]

    fig, ax = plt.subplots(figsize=(7, 3.6))
    r = res.iloc[::-1]
    bars = ax.barh(
        r["model"], r["balanced_accuracy"], xerr=r["balanced_accuracy_sd"],
        color=["#4d9221" if m == best else "#9ecae1" for m in r["model"]],
        error_kw={"lw": 1, "capsize": 3, "ecolor": "#555"},
    )
    ax.axvline(0.25, ls="--", c="grey", lw=1)
    ax.text(0.255, -0.4, "random (4 classes)", fontsize=7, color="grey")
    ax.set_xlabel("Balanced accuracy (5-fold CV x 6 repeats)")
    ax.set_xlim(0, 1)
    ax.set_title("Model comparison: CHEM21 class prediction")
    fig.savefig(RESULTS / "fig4_model_comparison.png")
    plt.close(fig)
    return res, best


def evaluate_best_classifier(df: pd.DataFrame, best_name: str) -> dict:
    X, y = df[FEATURE_NAMES], df["chem21_class"]
    model = candidate_classifiers()[best_name]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=RANDOM_STATE)

    y_pred = cross_val_predict(model, X, y, cv=cv, n_jobs=-1)
    report = classification_report(
        y, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
    )
    print("\n  Out-of-fold classification report (%s):" % best_name)
    print(
        classification_report(y, y_pred, labels=CLASS_ORDER, zero_division=0)
    )

    cm = confusion_matrix(y, y_pred, labels=CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASS_ORDER, rotation=35, ha="right", fontsize=7)
    ax.set_yticks(range(4)); ax.set_yticklabels(CLASS_ORDER, fontsize=7)
    thresh = cm.max() / 2
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True (CHEM21)")
    ax.set_title(f"Out-of-fold confusion matrix\n{best_name}")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(RESULTS / "fig5_confusion_matrix.png")
    plt.close(fig)

    # "Adjacent-class" accuracy: how often the prediction is within one rank.
    rank = {k: i for i, k in enumerate(CLASS_ORDER)}
    off = np.abs([rank[a] - rank[b] for a, b in zip(y, y_pred)])
    within_one = float((off <= 1).mean())
    print(f"  Exact-class accuracy      : {(off == 0).mean():.3f}")
    print(f"  Within-one-class accuracy : {within_one:.3f}")

    # Permutation importance on the fitted model
    model.fit(X, y)
    perm = permutation_importance(
        model, X, y, n_repeats=30, random_state=RANDOM_STATE,
        scoring="balanced_accuracy", n_jobs=-1,
    )
    imp = (
        pd.DataFrame(
            {"descriptor": FEATURE_NAMES,
             "importance": perm.importances_mean,
             "sd": perm.importances_std}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    imp.to_csv(RESULTS / "descriptor_importance.csv", index=False)

    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.barh(top["descriptor"], top["importance"], xerr=top["sd"],
            color="#2166ac", error_kw={"lw": 0.8, "ecolor": "#888"})
    ax.set_xlabel("Drop in balanced accuracy when shuffled")
    ax.set_title("Top 15 descriptors by permutation importance")
    fig.savefig(RESULTS / "fig6_descriptor_importance.png")
    plt.close(fig)
    print("\n  Most informative descriptors: "
          + ", ".join(imp.head(5)["descriptor"]))

    return {
        "model": best_name,
        "exact_accuracy": float((off == 0).mean()),
        "within_one_class_accuracy": within_one,
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        "per_class": report,
        "top_descriptors": imp.head(10).to_dict("records"),
    }


# --------------------------------------------------------------------------
# 4. Task B - regression on S / H / E sub-scores
# --------------------------------------------------------------------------
def regress_subscores(df: pd.DataFrame) -> dict:
    X = df[FEATURE_NAMES]
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    out, preds = {}, {}

    for target in REGRESSION_TARGETS:
        y = df[target].astype(float)
        model = Pipeline(
            [("scale", StandardScaler()),
             ("model", RandomForestRegressor(
                 n_estimators=800, random_state=RANDOM_STATE, n_jobs=-1))]
        )
        y_hat = cross_val_predict(model, X, y, cv=cv, n_jobs=-1)
        preds[target] = y_hat
        out[target] = {
            "r2": float(r2_score(y, y_hat)),
            "mae": float(mean_absolute_error(y, y_hat)),
            "target_sd": float(y.std()),
        }
        print(f"    {target:20s} R2 = {out[target]['r2']:+.3f}   "
              f"MAE = {out[target]['mae']:.2f} (target SD {y.std():.2f})")

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, target in zip(axes, REGRESSION_TARGETS):
        y = df[target].astype(float)
        ax.scatter(y, preds[target], s=28, alpha=0.75, color="#2166ac",
                   edgecolor="white", linewidth=0.5)
        lo, hi = 0, 10.5
        ax.plot([lo, hi], [lo, hi], "--", c="grey", lw=1)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"CHEM21 {target.replace('score_', '')}")
        ax.set_ylabel("Predicted (out-of-fold)")
        ax.set_title(f"{target.replace('score_', '').title()}  "
                     f"(R2={out[target]['r2']:+.2f})", fontsize=9)
    fig.suptitle("Random Forest regression on CHEM21 S/H/E sub-scores", y=1.04)
    fig.savefig(RESULTS / "fig7_subscore_regression.png")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# 5. Applicability domain
# --------------------------------------------------------------------------
def applicability_domain(df: pd.DataFrame) -> dict:
    """
    Nearest-neighbour Tanimoto similarity within the training set. A query
    molecule less similar to the set than this threshold is outside the domain
    the model has seen, and its prediction should not be trusted.
    """
    fps = [morgan_fingerprint(to_mol(s)) for s in df["smiles"]]
    nn = []
    for i, fp in enumerate(fps):
        sims = DataStructs.BulkTanimotoSimilarity(fp, fps)
        sims[i] = -1.0
        nn.append(max(sims))
    nn = np.array(nn)
    threshold = float(np.percentile(nn, 5))

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.hist(nn, bins=22, color="#9ecae1", edgecolor="white")
    ax.axvline(threshold, color="#b2182b", ls="--", lw=1.4,
               label=f"5th percentile = {threshold:.2f}")
    ax.set_xlabel("Tanimoto similarity to nearest other solvent (ECFP4)")
    ax.set_ylabel("Count")
    ax.set_title("Applicability domain of the training set")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(RESULTS / "fig8_applicability_domain.png")
    plt.close(fig)

    print(f"    Median nearest-neighbour similarity: {np.median(nn):.2f}")
    print(f"    Applicability-domain threshold     : {threshold:.2f}")
    return {"threshold_tanimoto": threshold, "median_nn_similarity": float(np.median(nn))}


# --------------------------------------------------------------------------
# 6. Persist for the app
# --------------------------------------------------------------------------
def fit_and_save(
    df: pd.DataFrame,
    best_name: str,
    ad: dict,
    class_metrics: dict,
    reg_metrics: dict,
) -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    X = df[FEATURE_NAMES]

    clf = candidate_classifiers()[best_name]
    clf.fit(X, df["chem21_class"])

    regressors = {}
    for target in REGRESSION_TARGETS:
        reg = Pipeline(
            [("scale", StandardScaler()),
             ("model", RandomForestRegressor(
                 n_estimators=800, random_state=RANDOM_STATE, n_jobs=-1))]
        )
        reg.fit(X, df[target].astype(float))
        regressors[target] = reg

    joblib.dump(
        {
            "classifier": clf,
            "classifier_name": best_name,
            "regressors": regressors,
            "feature_names": FEATURE_NAMES,
            "class_order": CLASS_ORDER,
            "applicability_domain": ad,
            # Real measured performance, so the app never hardcodes a number.
            "classification_metrics": class_metrics,
            "regression_metrics": reg_metrics,
            "n_training_solvents": int(len(df)),
            "training_smiles": df["smiles"].tolist(),
            "training_names": df["name"].tolist(),
            "training_classes": df["chem21_class"].tolist(),
        },
        MODELS / "green_solvent_model.joblib",
        compress=3,
    )
    print(f"  Saved {MODELS / 'green_solvent_model.joblib'}")


# --------------------------------------------------------------------------
def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("=" * 74)
    print("ML Screening of Green Industrial Solvents Using Molecular Descriptors")
    print("=" * 74)

    print("\n[1/6] Loading dataset and computing descriptors")
    df = load_dataset()

    print("\n[2/6] Exploratory analysis")
    explore(df)

    print("\n[3/6] Task A - comparing classifiers (CHEM21 class)")
    comparison, best = compare_classifiers(df)
    print(f"\n  Best model: {best}")

    print("\n[4/6] Task A - evaluating best classifier")
    class_metrics = evaluate_best_classifier(df, best)

    print("\n[5/6] Task B - regression on S/H/E sub-scores")
    reg_metrics = regress_subscores(df)

    print("\n[6/6] Applicability domain and model export")
    ad = applicability_domain(df)
    fit_and_save(df, best, ad, class_metrics, reg_metrics)

    metrics = {
        "dataset": {
            "n_solvents": int(len(df)),
            "n_descriptors": len(FEATURE_NAMES),
            "class_counts": df["chem21_class"].value_counts().to_dict(),
            "source_doi": "10.1039/C5GC01008J",
        },
        "classification": class_metrics,
        "model_comparison": comparison.to_dict("records"),
        "regression": reg_metrics,
        "applicability_domain": ad,
        "caveat": (
            "n=76 is the whole CHEM21 guide, not a sample of a large corpus. "
            "All figures are cross-validated estimates with wide intervals; "
            "the Highly Hazardous class has only 8 members. Use as a "
            "hypothesis-generating screen, not as a substitute for the "
            "CHEM21 assessment."
        ),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\n" + "=" * 74)
    print(f"Done. Figures and metrics in {RESULTS}, model in {MODELS}.")
    print("=" * 74)


if __name__ == "__main__":
    main()
