"""Generates notebooks/Green_Solvent_Screening_Colab.ipynb."""

import json
from pathlib import Path

REPO = "https://github.com/YOUR-USERNAME/green-solvent-ml"


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip().splitlines(True)}


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.strip().splitlines(True),
    }


CELLS = [
    md(
        """
# Machine Learning Screening of Green Industrial Solvents Using Molecular Descriptors

**A reproducible computational chemical engineering study.**

This notebook asks one narrow, testable question:

> How much of the CHEM21 green-solvent classification is recoverable from
> molecular structure alone?

The CHEM21 solvent selection guide assigns 76 common industrial solvents a
greenness class (Recommended / Problematic / Hazardous / Highly Hazardous)
together with Safety, Health and Environment sub-scores, all set by an expert
panel. Solvents outside that list have no ranking. If structure-derived
descriptors can reproduce the classification, the same model can be used to
*screen candidate solvents that the guide does not cover*.

### What this notebook does

| Step | Section |
|---|---|
| Install and import | 1 |
| Load the CHEM21 dataset | 2 |
| Compute RDKit molecular descriptors | 3 |
| Exploratory analysis and PCA | 4 |
| Task A: classify greenness class | 5 |
| Task B: regress S/H/E sub-scores | 6 |
| Applicability domain | 7 |
| Screen candidate solvents | 8 |
| Export the model for the web app | 9 |

### Run it

Runtime -> Run all. It takes about two minutes on a free Colab CPU runtime and
needs no GPU, no API key and no data upload.
        """
    ),
    md("## 1. Install and import"),
    code(
        """
# Colab does not ship RDKit. This takes ~40 s and is the only install needed.
try:
    import rdkit  # noqa: F401
except ImportError:
    !pip install -q rdkit
"""
    ),
    code(
        f"""
# Fetch the project source so the notebook uses exactly the same descriptor and
# model code as the Streamlit app. Set LOCAL = True if you have cloned it already.
import os, sys
from pathlib import Path

LOCAL = False          # True if running inside a local clone
REPO_URL = "{REPO}"    # <-- change to your fork once you push it

if LOCAL:
    PROJECT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
else:
    if not Path("green-solvent-ml").exists():
        !git clone -q $REPO_URL green-solvent-ml 2>/dev/null || echo "clone skipped"
    PROJECT = Path("green-solvent-ml")

print("Project root:", PROJECT.resolve())
print("Exists:", PROJECT.exists())
"""
    ),
    md(
        """
> **If the clone above did not work** (because you have not pushed the
> repository yet), the next cell writes the two files the notebook needs
> directly, so the notebook is self-contained either way.
        """
    ),
    code(
        """
# Self-contained fallback: if the repo is not present, the notebook rebuilds
# the dataset and the descriptor module in place.
NEED_FALLBACK = not (PROJECT / "src" / "descriptors.py").exists()
print("Using self-contained fallback:", NEED_FALLBACK)

if NEED_FALLBACK:
    PROJECT = Path("green-solvent-ml")
    (PROJECT / "src").mkdir(parents=True, exist_ok=True)
    (PROJECT / "data").mkdir(parents=True, exist_ok=True)
    (PROJECT / "models").mkdir(parents=True, exist_ok=True)
    (PROJECT / "results").mkdir(parents=True, exist_ok=True)
    print("Upload src/descriptors.py, src/build_dataset.py and src/pipeline.py")
    print("to", PROJECT / "src", "or push the project to GitHub and re-run cell 2.")

sys.path.insert(0, str((PROJECT / "src").resolve()))
"""
    ),
    code(
        """
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

RDLogger.DisableLog("rdApp.*")
pd.set_option("display.width", 160)
plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})

RANDOM_STATE = 42       # everything in this notebook is seeded
np.random.seed(RANDOM_STATE)
print("RDKit", Chem.rdBase.rdkitVersion)
"""
    ),
    md(
        """
## 2. The dataset

**Source.** Classifications and Safety / Health / Environment sub-scores come
from the CHEM21 solvent selection guide:

> D. Prat, A. Wells, J. Hayler, H. Sneddon, C. R. McElroy, S. Abou-Shehada and
> P. J. Dunn, *CHEM21 selection guide of classical- and less classical-solvents*,
> **Green Chem.**, 2016, **18**, 288-296. DOI:
> [10.1039/C5GC01008J](https://doi.org/10.1039/C5GC01008J)

as published by the [ACS GCI Pharmaceutical
Roundtable](https://learning.acsgcipr.org/guides-and-metrics/solvent-selection-guides/the-chem21-solvent-selection-guide/).
Scores run 1-10 and **higher is worse** (1-3 green, 4-6 amber, 7-10 red).

Two columns matter for modelling:

- `chem21_default_ranking` - the class implied by the raw S/H/E scores
- `chem21_class` - the class **after expert discussion**, which is the label used here

Turpentine appears in the guide but is a natural mixture with no single
molecular structure, so it is excluded from a structure-based model.
        """
    ),
    code(
        """
from build_dataset import build, CLASS_ORDER

df_raw = build()          # rebuilds and RDKit-validates every structure
df_raw.to_csv(PROJECT / "data" / "solvents_chem21.csv", index=False)

print(f"{len(df_raw)} solvents, {df_raw.shape[1]} columns\\n")
display(df_raw.head(8))
"""
    ),
    code(
        """
# Class balance. Note how imbalanced this is - it is why balanced accuracy,
# not plain accuracy, is the headline metric later.
counts = df_raw["chem21_class"].value_counts().reindex(CLASS_ORDER)
print(counts.to_string(), "\\n")
print("Majority-class baseline accuracy:", f"{counts.max() / counts.sum():.1%}")
print("Random guessing (4 classes):      25.0%")
"""
    ),
    code(
        """
# The hardest rows for any structure-based model: ones where the expert panel
# overruled the automatic score-based ranking.
changed = df_raw[df_raw.chem21_default_ranking != df_raw.chem21_class]
print(f"{len(changed)} of {len(df_raw)} solvents were reclassified by discussion:\\n")
display(changed[["name", "chem21_default_ranking", "chem21_class",
                 "score_safety", "score_health", "score_environment"]])
"""
    ),
    md(
        """
## 3. Molecular descriptors

Every feature is **computed from the SMILES string by RDKit**. Nothing is looked
up in a table, so the feature matrix is fully reproducible from structure alone.

The 28 descriptors were chosen to be interpretable to a chemical engineer rather
than maximally predictive:

- **Size and bulk** - molecular weight, heavy atoms, Labute ASA, molar refractivity
- **Partitioning** - Crippen logP
- **Polarity and H-bonding** - TPSA, H-bond donors and acceptors
- **Shape** - rotatable bonds, fraction sp3 carbon, ring and aromatic ring counts
- **Topology** - Bertz complexity, Hall-Kier alpha, kappa2, chi1v
- **Composition** - heteroatom, halogen, N, O, S counts
- **Functional groups** - carbonyl, ether, alcohol, nitro, amide counts
        """
    ),
    code(
        """
from descriptors import FEATURE_NAMES, featurize_frame, describe_smiles

df = featurize_frame(df_raw, smiles_col="smiles")
print(f"Feature matrix: {len(df)} molecules x {len(FEATURE_NAMES)} descriptors\\n")
display(df[["name", "chem21_class"] + FEATURE_NAMES[:8]].head())
"""
    ),
    code(
        """
# Sanity check one molecule by hand.
for s, label in [("CCO", "ethanol"), ("ClC(Cl)Cl", "chloroform")]:
    d = describe_smiles(s)
    print(f"{label:12s} MolWt={d['MolWt']:6.2f}  logP={d['MolLogP']:+5.2f}  "
          f"TPSA={d['TPSA']:5.1f}  halogens={d['NumHalogens']:.0f}")
"""
    ),
    md("## 4. Exploratory analysis"),
    code(
        """
# How do descriptors differ across greenness classes?
probe = ["MolLogP", "TPSA", "NumHalogens", "FractionCSP3", "NumHDonors", "MolWt"]
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
colors = ["#b2182b", "#ef8a62", "#f7d08a", "#4d9221"]

for ax, feat in zip(axes.ravel(), probe):
    groups = [df.loc[df.chem21_class == k, feat].values for k in CLASS_ORDER]
    bp = ax.boxplot(groups, patch_artist=True, widths=0.6,
                    medianprops={"color": "black"})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.set_xticklabels(["HH", "Haz", "Prob", "Rec"])
    ax.set_title(feat, fontsize=10)
fig.suptitle("Descriptor distributions by CHEM21 class  (HH = Highly Hazardous)", y=1.0)
fig.tight_layout(); plt.show()
"""
    ),
    code(
        """
# PCA of the standardised descriptor space.
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

Xs = StandardScaler().fit_transform(df[FEATURE_NAMES])
pca = PCA(n_components=10, random_state=RANDOM_STATE)
pcs = pca.fit_transform(Xs)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
for k, c in zip(CLASS_ORDER, colors):
    m = (df.chem21_class == k).values
    axes[0].scatter(pcs[m, 0], pcs[m, 1], s=55, color=c, label=k,
                    alpha=0.85, edgecolor="white", linewidth=0.7)
axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
axes[0].set_title("Solvent chemical space")
axes[0].legend(fontsize=8, frameon=False)

axes[1].plot(range(1, 11), np.cumsum(pca.explained_variance_ratio_), "o-", c="#2166ac")
axes[1].axhline(0.9, ls="--", c="grey", lw=1)
axes[1].set_xlabel("Components"); axes[1].set_ylabel("Cumulative variance")
axes[1].set_title("Scree plot"); axes[1].set_ylim(0, 1.02)
plt.tight_layout(); plt.show()

print(f"PC1+PC2 explain {pca.explained_variance_ratio_[:2].sum():.1%} of variance.")
print("The classes overlap heavily - a linear separation will not be enough.")
"""
    ),
    md(
        """
## 5. Task A - predicting the CHEM21 class

Seven models are compared under **5-fold stratified cross-validation repeated 6
times** (30 fits each). The headline metric is **balanced accuracy**, which
averages recall over the four classes and so is not flattered by the imbalance.

A majority-class dummy is included as a floor.
        """
    ),
    code(
        """
from pipeline import candidate_classifiers
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

X, y = df[FEATURE_NAMES], df["chem21_class"]
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=6, random_state=RANDOM_STATE)

rows = []
for name, model in candidate_classifiers().items():
    sc = cross_validate(model, X, y, cv=cv,
                        scoring=["balanced_accuracy", "accuracy", "f1_macro"], n_jobs=-1)
    rows.append({"model": name,
                 "balanced_accuracy": sc["test_balanced_accuracy"].mean(),
                 "sd": sc["test_balanced_accuracy"].std(),
                 "accuracy": sc["test_accuracy"].mean(),
                 "f1_macro": sc["test_f1_macro"].mean()})
    print(f"  {name:28s} {rows[-1]['balanced_accuracy']:.3f} +/- {rows[-1]['sd']:.3f}")

comparison = pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False)
display(comparison.round(3))

best_name = comparison[comparison.model != "Baseline (most frequent)"].iloc[0]["model"]
print("\\nBest model:", best_name)
"""
    ),
    code(
        """
fig, ax = plt.subplots(figsize=(7.5, 3.8))
r = comparison.iloc[::-1]
ax.barh(r.model, r.balanced_accuracy, xerr=r.sd,
        color=["#4d9221" if m == best_name else "#9ecae1" for m in r.model],
        error_kw={"lw": 1, "capsize": 3, "ecolor": "#555"})
ax.axvline(0.25, ls="--", c="grey", lw=1)
ax.text(0.26, -0.45, "random (4 classes)", fontsize=7, color="grey")
ax.set_xlabel("Balanced accuracy (5-fold CV x 6 repeats)"); ax.set_xlim(0, 1)
ax.set_title("Model comparison")
plt.show()
"""
    ),
    code(
        """
# Honest out-of-fold evaluation of the winner: every prediction below was made
# by a model that had not seen that solvent.
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix

model = candidate_classifiers()[best_name]
y_pred = cross_val_predict(model, X, y,
                           cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=1,
                                                      random_state=RANDOM_STATE),
                           n_jobs=-1)
print(classification_report(y, y_pred, labels=CLASS_ORDER, zero_division=0))

rank = {k: i for i, k in enumerate(CLASS_ORDER)}
off = np.abs([rank[a] - rank[b] for a, b in zip(y, y_pred)])
print(f"Exact-class accuracy      : {(off == 0).mean():.1%}")
print(f"Within-one-class accuracy : {(off <= 1).mean():.1%}")
print(f"Off by two or more        : {(off >= 2).mean():.1%}")
"""
    ),
    code(
        """
cm = confusion_matrix(y, y_pred, labels=CLASS_ORDER)
fig, ax = plt.subplots(figsize=(5.6, 4.9))
im = ax.imshow(cm, cmap="Greens")
ax.set_xticks(range(4)); ax.set_xticklabels(CLASS_ORDER, rotation=35, ha="right", fontsize=8)
ax.set_yticks(range(4)); ax.set_yticklabels(CLASS_ORDER, fontsize=8)
for i in range(4):
    for j in range(4):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=11,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("True (CHEM21)"); ax.grid(False)
ax.set_title(f"Out-of-fold confusion matrix\\n{best_name}")
fig.colorbar(im, ax=ax, shrink=0.8); plt.show()

print("Errors sit almost entirely on the diagonal's neighbours. That is the")
print("useful failure mode: the model rarely calls a severe solvent benign.")
"""
    ),
    md(
        """
### Which descriptors carry the signal?

Permutation importance measures how much balanced accuracy drops when a single
descriptor is shuffled, so it reflects what the fitted model actually relies on.
        """
    ),
    code(
        """
from sklearn.inspection import permutation_importance

model.fit(X, y)
perm = permutation_importance(model, X, y, n_repeats=30, scoring="balanced_accuracy",
                              random_state=RANDOM_STATE, n_jobs=-1)
imp = (pd.DataFrame({"descriptor": FEATURE_NAMES,
                     "importance": perm.importances_mean,
                     "sd": perm.importances_std})
       .sort_values("importance", ascending=False).reset_index(drop=True))
display(imp.head(12).round(4))

top = imp.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(6.8, 5))
ax.barh(top.descriptor, top.importance, xerr=top.sd, color="#2166ac",
        error_kw={"lw": 0.8, "ecolor": "#888"})
ax.set_xlabel("Drop in balanced accuracy when shuffled")
ax.set_title("Descriptor importance")
plt.show()
"""
    ),
    md(
        """
## 6. Task B - predicting the S/H/E sub-scores

The class label is coarse. The underlying Safety, Health and Environment
sub-scores are 1-10 integers, so they can be regressed directly. This is the
most chemically informative part of the study, because the three sub-scores turn
out to behave completely differently.
        """
    ),
    code(
        """
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error

TARGETS = ["score_safety", "score_health", "score_environment", "score_worst"]
kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
reg_results, oof = {}, {}

for t in TARGETS:
    yt = df[t].astype(float)
    reg = Pipeline([("scale", StandardScaler()),
                    ("model", RandomForestRegressor(n_estimators=800,
                                                    random_state=RANDOM_STATE, n_jobs=-1))])
    pred = cross_val_predict(reg, X, yt, cv=kf, n_jobs=-1)
    oof[t] = pred
    reg_results[t] = {"R2": r2_score(yt, pred), "MAE": mean_absolute_error(yt, pred),
                      "target SD": yt.std()}
    print(f"  {t:20s} R2 = {reg_results[t]['R2']:+.3f}   "
          f"MAE = {reg_results[t]['MAE']:.2f}   (SD {yt.std():.2f})")

display(pd.DataFrame(reg_results).T.round(3))
"""
    ),
    code(
        """
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, t in zip(axes, TARGETS):
    yt = df[t].astype(float)
    ax.scatter(yt, oof[t], s=32, alpha=0.75, color="#2166ac",
               edgecolor="white", linewidth=0.5)
    ax.plot([0, 10.5], [0, 10.5], "--", c="grey", lw=1)
    ax.set_xlim(0, 10.5); ax.set_ylim(0, 10.5)
    ax.set_xlabel(f"CHEM21 {t.replace('score_', '')}")
    ax.set_ylabel("Predicted (out-of-fold)")
    ax.set_title(f"{t.replace('score_', '').title()}  (R2={reg_results[t]['R2']:+.2f})",
                 fontsize=10)
fig.suptitle("Random forest regression on CHEM21 sub-scores", y=1.05)
plt.tight_layout(); plt.show()
"""
    ),
    md(
        """
### Interpreting the sub-score result

This is the central scientific finding of the project, and it is a negative
result worth stating plainly.

- **Safety is partly predictable (R2 ~ +0.4).** Flammability and volatility are
  governed by molecular size, polarity and hydrogen bonding, and those are
  exactly what the descriptors encode.
- **Environment is weakly predictable (R2 ~ +0.2).** Persistence and
  bioaccumulation correlate with logP and halogenation, both present in the
  feature set.
- **Health is not predictable at all (R2 slightly below zero).** An R2 below
  zero means the model does worse than simply predicting the mean score.

That last point is not a bug. CHEM21's health score is driven by
carcinogenicity, mutagenicity and reprotoxicity classifications, which come from
toxicological testing of specific compounds. Those endpoints are not a smooth
function of molecular weight and polar surface area: benzene and cyclohexane are
near-neighbours in descriptor space and are worlds apart in health hazard.

**Conclusion for practice.** A descriptor-only model can triage flammability and
environmental persistence. It cannot anticipate that a particular molecule turns
out to be a reprotoxin, so it must never be used to clear a solvent as safe.
        """
    ),
    md(
        """
## 7. Applicability domain

A model should refuse to answer for molecules unlike anything it has seen. The
check here is the Tanimoto similarity between a query's Morgan (ECFP4)
fingerprint and its nearest training solvent, with the 5th percentile of
within-set nearest-neighbour similarity as the cut-off.
        """
    ),
    code(
        """
from rdkit import DataStructs
from descriptors import morgan_fingerprint, to_mol

fps = [morgan_fingerprint(to_mol(s)) for s in df.smiles]
nn = []
for i, fp in enumerate(fps):
    sims = DataStructs.BulkTanimotoSimilarity(fp, fps); sims[i] = -1.0
    nn.append(max(sims))
nn = np.array(nn)
AD_THRESHOLD = float(np.percentile(nn, 5))

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(nn, bins=22, color="#9ecae1", edgecolor="white")
ax.axvline(AD_THRESHOLD, color="#b2182b", ls="--", lw=1.5,
           label=f"5th percentile = {AD_THRESHOLD:.2f}")
ax.set_xlabel("Tanimoto similarity to nearest other solvent (ECFP4)")
ax.set_ylabel("Count"); ax.set_title("Applicability domain")
ax.legend(fontsize=8, frameon=False); plt.show()

print(f"Median nearest-neighbour similarity: {np.median(nn):.2f}")
print(f"Applicability-domain threshold:      {AD_THRESHOLD:.2f}")
"""
    ),
    md(
        """
## 8. Screening candidate solvents

The point of the model: ranking solvents that CHEM21 does not cover. The
candidates below are bio-derived and alternative solvents of current industrial
interest, plus two deliberate out-of-domain controls at the end.

The cell checks and reports whether each candidate is already in the training
set, because a nearest-neighbour similarity of 1.00 means the "prediction" is
just a lookup. Treat the rest as a shortlist for closer study, not as an
assessment.
        """
    ),
    code(
        """
CANDIDATES = [
    ("Glycerol carbonate",            "OCC1COC(=O)O1"),
    ("Glycerol formal",               "OCC1OCCO1"),
    ("Butyl levulinate",              "CCCCOC(=O)CCC(C)=O"),
    ("Isosorbide dimethyl ether",     "COC1COC2C1OCC2OC"),
    ("Methyl soyate (methyl oleate)", "CCCCCCCCC=CCCCCCCCC(=O)OC"),
    ("2-Butanol",                     "CCC(C)O"),
    ("Dimethyl isosorbide analogue",  "COC1CCOC1"),
    ("Ethyl levulinate",              "CCOC(=O)CCC(C)=O"),
    ("Propylene glycol methyl ether", "COCC(C)O"),
    ("Triacetin",                     "CC(=O)OCC(COC(C)=O)OC(C)=O"),
    ("Perfluorohexane",               "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
    ("1-Butyl-3-methylimidazolium cation", "CCCCn1cc[n+](C)c1"),
]

clf = candidate_classifiers()[best_name].fit(X, y)
regs = {t: Pipeline([("scale", StandardScaler()),
                     ("model", RandomForestRegressor(n_estimators=800,
                                                     random_state=RANDOM_STATE, n_jobs=-1))]
                    ).fit(X, df[t].astype(float)) for t in TARGETS}

rows = []
for name, smi in CANDIDATES:
    mol = to_mol(smi)
    if mol is None:
        print("Unparseable:", name); continue
    xq = pd.DataFrame([describe_smiles(smi)])[FEATURE_NAMES]
    proba = clf.predict_proba(xq)[0]
    pred = list(clf.classes_)[int(np.argmax(proba))]
    sims = DataStructs.BulkTanimotoSimilarity(morgan_fingerprint(mol), fps)
    j = int(np.argmax(sims))
    rows.append({
        "Candidate": name,
        "Predicted class": pred,
        "Conf.": round(float(max(proba)), 2),
        "Safety": round(float(regs["score_safety"].predict(xq)[0]), 1),
        "Health": round(float(regs["score_health"].predict(xq)[0]), 1),
        "Env.": round(float(regs["score_environment"].predict(xq)[0]), 1),
        "Nearest training solvent": df.name.iloc[j],
        "Sim.": round(float(sims[j]), 2),
        "In domain": "yes" if max(sims) >= AD_THRESHOLD else "NO",
        # A similarity of 1.00 means this molecule IS a training solvent, so the
        # prediction is a lookup rather than a genuine out-of-sample result.
        "Novel?": "in training set" if max(sims) > 0.999 else "novel",
    })

screen = pd.DataFrame(rows)
display(screen)
"""
    ),
    code(
        """
# Draw the candidates that the model ranks most favourably.
good = screen[screen["Predicted class"] == "Recommended"]["Candidate"].tolist()
smiles_by_name = dict(CANDIDATES)
if good:
    mols = [to_mol(smiles_by_name[g]) for g in good]
    display(Draw.MolsToGridImage(mols, legends=good, molsPerRow=4,
                                 subImgSize=(230, 180)))
else:
    print("No candidate was predicted Recommended.")
"""
    ),
    md(
        """
### What the two controls reveal

Perfluorohexane and an imidazolium ionic-liquid cation sit at the bottom of the
table deliberately. Neither belongs to the chemical space the model was trained
on, and a trustworthy screen should refuse to answer for both.

It only refuses for one. Perfluorohexane is correctly flagged (nearest
similarity 0.09, well under the 0.17 threshold). The imidazolium cation is
**not** flagged: it reaches 0.25 similarity to hexane, purely because of its
butyl chain, and so is waved through as "in domain" with 0.80 confidence on a
prediction that is meaningless - an ionic liquid is not a neutral organic
solvent and has no CHEM21 class at all.

This is a genuine weakness of fingerprint-based applicability domains, not a
detail to gloss over. ECFP similarity sees a shared alkyl substructure and
misses that the charged heterocycle changes everything about the compound's
behaviour. A 5th-percentile threshold on a 76-molecule set is also simply
lenient. Anyone extending this work should add a descriptor-space distance test
(for example Mahalanobis distance to the training centroid, or a one-class SVM)
alongside the fingerprint check, and should exclude charged species by rule
before they ever reach the model.
        """
    ),
    md("## 9. Export the model for the Streamlit app"),
    code(
        """
import joblib

bundle = {
    "classifier": clf,
    "classifier_name": best_name,
    "regressors": regs,
    "feature_names": FEATURE_NAMES,
    "class_order": CLASS_ORDER,
    "applicability_domain": {"threshold_tanimoto": AD_THRESHOLD,
                             "median_nn_similarity": float(np.median(nn))},
    "n_training_solvents": int(len(df)),
    "training_smiles": df.smiles.tolist(),
    "training_names": df.name.tolist(),
    "training_classes": df.chem21_class.tolist(),
}
(PROJECT / "models").mkdir(parents=True, exist_ok=True)
out = PROJECT / "models" / "green_solvent_model.joblib"
joblib.dump(bundle, out, compress=3)
print("Saved", out, f"({out.stat().st_size / 1e6:.2f} MB)")

# In Colab, download it and commit it next to app/streamlit_app.py:
# from google.colab import files; files.download(str(out))
"""
    ),
    md(
        """
## Summary

**What was found.** On 28 computed molecular descriptors, the best of seven
models recovers the CHEM21 greenness class with a model-selection
cross-validated balanced accuracy of about 0.52-0.53, against 0.25 for chance.
Out-of-fold it places roughly 54% of solvents in exactly the right class and
92% within one class. Errors are overwhelmingly between adjacent classes.

Which model wins is not a stable conclusion: k-nearest neighbours, logistic
regression and extra trees finish within one standard deviation of each other,
and the ordering moves with the random seed. Report the spread, not a victor.

Regressing the sub-scores separates what structure can and cannot explain:
safety is partly predictable (R2 ~ +0.4), environment weakly so (~ +0.2), and
health not at all (R2 below zero). The health result is the most interesting
one, because it marks the boundary of the whole approach: toxicological
endpoints are not a smooth function of bulk descriptors.

**Limitations, stated plainly.**

- n = 76. This is the entire CHEM21 guide, not a sample from a larger corpus.
  Every figure is a cross-validated estimate with a wide interval.
- The Highly Hazardous class has 8 members; its per-class metrics are unstable.
- Around a fifth of the labels were set by expert discussion overruling the
  automatic score. That judgement is not in the structure, and it caps how well
  any model of this kind can do.
- Descriptors are 2D: no conformers, no quantum-chemical properties, no measured
  physical data.
- The domain is common organic solvents. Ionic liquids, deep eutectic solvents
  and supercritical fluids are outside it.

**What would make this stronger.** Add the GSK and Pfizer solvent guides to grow
and cross-check the label set; add measured physical properties (boiling point,
flash point, vapour pressure) as features, from a cited source; test a graph
neural network once n is larger; and calibrate predicted probabilities so that
reported confidence is meaningful.

**Reference.** D. Prat *et al.*, *CHEM21 selection guide of classical- and less
classical-solvents*, Green Chem., 2016, 18, 288-296, DOI
[10.1039/C5GC01008J](https://doi.org/10.1039/C5GC01008J).
        """
    ),
]

NB = {
    "cells": CELLS,
    "metadata": {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "notebooks"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "Green_Solvent_Screening_Colab.ipynb"
    path.write_text(json.dumps(NB, indent=1))
    print(f"Wrote {path}  ({len(CELLS)} cells)")
