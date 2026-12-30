"""
Green Solvent Screener - Streamlit app
======================================
Interactive front end for the descriptor-based CHEM21 greenness models.

Run locally:
    streamlit run app/streamlit_app.py

Deploy on Streamlit Community Cloud:
    push this repository to GitHub, then point the app at app/streamlit_app.py
    with requirements.txt at the repository root.

The app loads models/green_solvent_model.joblib, produced by src/pipeline.py.
If that file is missing it trains a model on the spot from
data/solvents_chem21.csv, so a fresh clone still works.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rdkit import Chem, DataStructs  # noqa: E402
from rdkit.Chem import Draw  # noqa: E402

from descriptors import (  # noqa: E402
    FEATURE_NAMES,
    describe_mol,
    morgan_fingerprint,
    to_mol,
)

st.set_page_config(
    page_title="Green Solvent Screener",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLASS_COLOR = {
    "Recommended": "#4d9221",
    "Problematic": "#c9a227",
    "Hazardous": "#ef8a62",
    "Highly Hazardous": "#b2182b",
}
CLASS_ORDER = ["Highly Hazardous", "Hazardous", "Problematic", "Recommended"]

DESCRIPTOR_HELP = {
    "MolWt": "Molecular weight (g/mol)",
    "MolLogP": "Crippen octanol-water logP - lipophilicity, drives bioaccumulation",
    "TPSA": "Topological polar surface area (A^2) - polarity proxy",
    "NumHDonors": "Hydrogen-bond donors",
    "NumHAcceptors": "Hydrogen-bond acceptors",
    "NumRotatableBonds": "Rotatable bonds - molecular flexibility",
    "FractionCSP3": "Fraction of sp3 carbons - saturation",
    "NumHalogens": "Halogen atoms - strongly associated with hazard classification",
    "NumAromaticRings": "Aromatic rings",
    "MolMR": "Molar refractivity - polarisability proxy",
    "HeteroFraction": "Heteroatoms as a fraction of heavy atoms",
    "TPSA_per_MolWt": "Polar surface area per unit mass",
}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_bundle() -> dict:
    import joblib

    path = ROOT / "models" / "green_solvent_model.joblib"
    if path.exists():
        return joblib.load(path)

    # Fallback: train from the dataset so a fresh clone is usable.
    st.warning(
        "No trained model found, so one is being trained now from "
        "data/solvents_chem21.csv. Run `python src/pipeline.py` to generate "
        "the saved model and the full set of research figures."
    )
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    from descriptors import featurize_frame

    df = featurize_frame(pd.read_csv(ROOT / "data" / "solvents_chem21.csv"))
    X = df[FEATURE_NAMES]

    clf = Pipeline(
        [("scale", StandardScaler()),
         ("model", CalibratedClassifierCV(
             SVC(C=10, gamma="scale", class_weight="balanced", random_state=42),
             ensemble=False, cv=3))]
    ).fit(X, df["chem21_class"])

    regressors = {}
    for t in ["score_safety", "score_health", "score_environment", "score_worst"]:
        regressors[t] = Pipeline(
            [("scale", StandardScaler()),
             ("model", RandomForestRegressor(n_estimators=400, random_state=42))]
        ).fit(X, df[t].astype(float))

    fps = [morgan_fingerprint(to_mol(s)) for s in df["smiles"]]
    nn = []
    for i, fp in enumerate(fps):
        sims = DataStructs.BulkTanimotoSimilarity(fp, fps)
        sims[i] = -1.0
        nn.append(max(sims))

    return {
        "classifier": clf,
        "classifier_name": "SVM (RBF), trained in-app",
        "regressors": regressors,
        "feature_names": FEATURE_NAMES,
        "class_order": CLASS_ORDER,
        "applicability_domain": {"threshold_tanimoto": float(np.percentile(nn, 5))},
        "n_training_solvents": len(df),
        "training_smiles": df["smiles"].tolist(),
        "training_names": df["name"].tolist(),
        "training_classes": df["chem21_class"].tolist(),
    }


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "solvents_chem21.csv")


@st.cache_resource(show_spinner=False)
def training_fingerprints(smiles: tuple[str, ...]):
    return [morgan_fingerprint(to_mol(s)) for s in smiles]


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
def predict(bundle: dict, mol: Chem.Mol) -> dict:
    feats = describe_mol(mol)
    X = pd.DataFrame([feats])[bundle["feature_names"]]

    clf = bundle["classifier"]
    proba = clf.predict_proba(X)[0]
    classes = list(clf.classes_)
    pred = classes[int(np.argmax(proba))]

    scores = {
        t: float(reg.predict(X)[0]) for t, reg in bundle["regressors"].items()
    }

    # Applicability domain
    fps = training_fingerprints(tuple(bundle["training_smiles"]))
    sims = DataStructs.BulkTanimotoSimilarity(morgan_fingerprint(mol), fps)
    order = np.argsort(sims)[::-1]
    threshold = bundle["applicability_domain"]["threshold_tanimoto"]

    neighbours = pd.DataFrame(
        {
            "Solvent": [bundle["training_names"][i] for i in order[:5]],
            "CHEM21 class": [bundle["training_classes"][i] for i in order[:5]],
            "Similarity": [round(sims[i], 3) for i in order[:5]],
        }
    )

    return {
        "features": feats,
        "probabilities": dict(zip(classes, proba)),
        "prediction": pred,
        "scores": scores,
        "max_similarity": float(max(sims)),
        "in_domain": float(max(sims)) >= threshold,
        "threshold": threshold,
        "neighbours": neighbours,
    }


def verdict_block(res: dict) -> None:
    pred = res["prediction"]
    conf = res["probabilities"][pred]
    color = CLASS_COLOR[pred]

    st.markdown(
        f"""
        <div style="border-left:6px solid {color};background:{color}14;
                    padding:0.9rem 1.1rem;border-radius:6px;margin-bottom:0.6rem;">
          <div style="font-size:0.78rem;text-transform:uppercase;
                      letter-spacing:0.08em;color:#666;">
            Predicted CHEM21 class
          </div>
          <div style="font-size:1.7rem;font-weight:650;color:{color};
                      line-height:1.25;">{pred}</div>
          <div style="font-size:0.85rem;color:#555;">
            model confidence {conf:.0%}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not res["in_domain"]:
        st.warning(
            f"**Outside the applicability domain.** The closest training "
            f"solvent has Tanimoto similarity {res['max_similarity']:.2f}, below "
            f"the {res['threshold']:.2f} threshold. This molecule is structurally "
            "unlike anything the model was trained on, so the prediction above "
            "is unreliable."
        )


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
def main() -> None:
    bundle = load_bundle()
    data = load_dataset()

    st.title("Green Solvent Screener")
    st.caption(
        "Predicting CHEM21 greenness classification from computed molecular "
        "descriptors. Machine Learning Screening of Green Industrial Solvents "
        "Using Molecular Descriptors."
    )

    with st.sidebar:
        st.header("About this model")
        st.markdown(
            f"""
- **Model:** {bundle['classifier_name']}
- **Training set:** {bundle['n_training_solvents']} solvents, the full CHEM21
  solvent selection guide
- **Features:** {len(bundle['feature_names'])} RDKit descriptors, computed
  from structure only
- **Labels:** CHEM21 ranking after expert discussion
            """
        )
        st.divider()
        st.subheader("Read this before trusting a number")
        cm = bundle.get("classification_metrics") or {}
        if cm:
            perf = (
                f"**{cm['exact_accuracy']:.0%} exact-class accuracy** and "
                f"**{cm['within_one_class_accuracy']:.0%} within one class** "
                f"(balanced accuracy {cm['balanced_accuracy']:.2f})"
            )
        else:
            perf = "measured by cross-validation in `src/pipeline.py`"
        st.markdown(
            f"""
The training set is {bundle['n_training_solvents']} solvents. Cross-validated
performance is {perf} on four classes, against 25% for random guessing.

So the model is useful for *ranking and triage*, and it separates benign from
severe far better than chance. It is **not** a replacement for a CHEM21
assessment, an SDS, or a regulatory review. A prediction of "Recommended" is a
reason to look closer, never a clearance to use a solvent.
            """
        )
        st.divider()
        st.caption(
            "Labels from the CHEM21 solvent selection guide, Prat et al., "
            "Green Chem., 2016, 18, 288-296 (DOI 10.1039/C5GC01008J), as "
            "published by the ACS GCI Pharmaceutical Roundtable."
        )

    tab_single, tab_batch, tab_explore, tab_about = st.tabs(
        ["Screen a solvent", "Batch screening", "Explore the dataset", "Method"]
    )

    # ---------------------------------------------------------------- single
    with tab_single:
        c1, c2 = st.columns([1, 1.45])

        with c1:
            st.subheader("Input")
            mode = st.radio(
                "Choose how to specify the molecule",
                ["Pick a known solvent", "Enter a SMILES string"],
                horizontal=False,
            )

            if mode == "Pick a known solvent":
                name = st.selectbox(
                    "Solvent", sorted(data["name"]),
                    index=sorted(data["name"]).index("Ethyl acetate"),
                )
                row = data[data["name"] == name].iloc[0]
                smiles = row["smiles"]
                st.caption(f"SMILES: `{smiles}`")
                st.info(
                    f"**Actual CHEM21 class: {row['chem21_class']}** "
                    f"(S/H/E = {row['score_safety']}/{row['score_health']}/"
                    f"{row['score_environment']}). This solvent is in the "
                    "training set, so the prediction below is not an "
                    "out-of-sample test."
                )
            else:
                smiles = st.text_input(
                    "SMILES", value="COC(=O)C1=CC=CC=C1",
                    help="Try CCOCCOC (a glycol ether) or O=C1OCC(C)O1.",
                )
                with st.expander("SMILES examples you can paste"):
                    st.code(
                        "CCCCOC(C)=O        n-butyl acetate\n"
                        "COC1CCCC1          cyclopentyl methyl ether\n"
                        "CC1CCC(=O)O1       gamma-valerolactone\n"
                        "OCC(O)CO           glycerol\n"
                        "CN(C)C=O           DMF\n"
                        "ClC(Cl)Cl          chloroform",
                        language="text",
                    )

            mol = to_mol(smiles)
            if mol is None:
                st.error("That SMILES string could not be parsed by RDKit.")
                st.stop()

            st.image(
                Draw.MolToImage(mol, size=(330, 230)),
                caption=Chem.MolToSmiles(mol),
            )

        with c2:
            st.subheader("Prediction")
            res = predict(bundle, mol)
            verdict_block(res)

            prob_df = (
                pd.DataFrame(
                    {"Class": list(res["probabilities"]),
                     "Probability": list(res["probabilities"].values())}
                )
                .set_index("Class")
                .reindex(CLASS_ORDER)
            )
            st.bar_chart(prob_df, height=190, color="#4d9221")

            st.markdown("**Predicted CHEM21 sub-scores** (1 = best, 10 = worst)")
            s = res["scores"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Safety", f"{s['score_safety']:.1f}")
            m2.metric("Health", f"{s['score_health']:.1f}")
            m3.metric("Environment", f"{s['score_environment']:.1f}")
            m4.metric("Worst of three", f"{s['score_worst']:.1f}")
            rm = bundle.get("regression_metrics") or {}
            if rm:
                parts = ", ".join(
                    f"{t.replace('score_', '')} {rm[t]['r2']:+.2f}"
                    for t in ["score_safety", "score_environment",
                              "score_worst", "score_health"]
                    if t in rm
                )
                st.caption(
                    f"Cross-validated R2: {parts}. The health score is not "
                    "predictable from these descriptors - see the Method tab."
                )

            st.markdown("**Nearest solvents in the training set**")
            st.dataframe(res["neighbours"], hide_index=True, width="stretch")

        st.divider()
        st.subheader("Computed molecular descriptors")
        feats = res["features"]
        desc_df = pd.DataFrame(
            {
                "Descriptor": list(feats),
                "Value": [round(v, 3) for v in feats.values()],
                "Meaning": [DESCRIPTOR_HELP.get(k, "") for k in feats],
            }
        )
        st.dataframe(desc_df, hide_index=True, width="stretch", height=330)

    # ----------------------------------------------------------------- batch
    with tab_batch:
        st.subheader("Screen many candidates at once")
        st.markdown(
            "Upload a CSV with a `smiles` column (an optional `name` column is "
            "used for labelling), or paste SMILES below, one per line."
        )

        up = st.file_uploader("CSV file", type=["csv"])
        pasted = st.text_area(
            "Or paste SMILES",
            value="COC1CCCC1\nCC1CCC(=O)O1\nCCOC(=O)C(C)O\nO=C1OCCO1\nCCCCCCCC",
            height=120,
        )

        queries: pd.DataFrame | None = None
        if up is not None:
            got = pd.read_csv(up)
            if "smiles" not in got.columns:
                st.error("That CSV has no `smiles` column.")
            else:
                queries = got
        elif pasted.strip():
            lines = [l.strip() for l in pasted.splitlines() if l.strip()]
            queries = pd.DataFrame({"smiles": lines})

        if queries is not None and st.button("Run screening", type="primary"):
            rows, bad = [], []
            prog = st.progress(0.0)
            for i, (_, q) in enumerate(queries.iterrows(), start=1):
                mol = to_mol(q["smiles"])
                if mol is None:
                    bad.append(q["smiles"])
                    continue
                r = predict(bundle, mol)
                rows.append(
                    {
                        "Name": q.get("name", "") or Chem.MolToSmiles(mol),
                        "SMILES": q["smiles"],
                        "Predicted class": r["prediction"],
                        "Confidence": round(r["probabilities"][r["prediction"]], 3),
                        "Safety": round(r["scores"]["score_safety"], 2),
                        "Health": round(r["scores"]["score_health"], 2),
                        "Environment": round(r["scores"]["score_environment"], 2),
                        "Worst score": round(r["scores"]["score_worst"], 2),
                        "Nearest training solvent": r["neighbours"].iloc[0]["Solvent"],
                        "Similarity": r["neighbours"].iloc[0]["Similarity"],
                        "In applicability domain": "yes" if r["in_domain"] else "NO",
                    }
                )
                prog.progress(i / max(len(queries), 1))
            prog.empty()

            if bad:
                st.warning(f"Skipped {len(bad)} unparseable SMILES: {bad[:6]}")

            if rows:
                out = pd.DataFrame(rows).sort_values(
                    ["Predicted class", "Worst score"],
                    key=lambda c: c.map(
                        {k: i for i, k in enumerate(CLASS_ORDER[::-1])}
                    ) if c.name == "Predicted class" else c,
                )
                st.dataframe(out, hide_index=True, width="stretch")
                st.download_button(
                    "Download results as CSV",
                    out.to_csv(index=False).encode(),
                    file_name="green_solvent_screening.csv",
                    mime="text/csv",
                )
                n_out = (out["In applicability domain"] == "NO").sum()
                if n_out:
                    st.info(
                        f"{n_out} of {len(out)} candidates fall outside the "
                        "applicability domain. Their predictions should be "
                        "treated as unsupported."
                    )

    # --------------------------------------------------------------- explore
    with tab_explore:
        st.subheader("The CHEM21 training set")
        c1, c2, c3, c4 = st.columns(4)
        counts = data["chem21_class"].value_counts()
        c1.metric("Solvents", len(data))
        c2.metric("Recommended", int(counts.get("Recommended", 0)))
        c3.metric("Problematic", int(counts.get("Problematic", 0)))
        c4.metric(
            "Hazardous or worse",
            int(counts.get("Hazardous", 0) + counts.get("Highly Hazardous", 0)),
        )

        pick = st.multiselect(
            "Filter by class", CLASS_ORDER, default=CLASS_ORDER,
        )
        fam = st.multiselect(
            "Filter by chemical family", sorted(data["family"].unique()),
        )
        view = data[data["chem21_class"].isin(pick)]
        if fam:
            view = view[view["family"].isin(fam)]

        st.dataframe(
            view[
                ["name", "formula", "family", "chem21_default_ranking",
                 "chem21_class", "score_safety", "score_health",
                 "score_environment", "smiles"]
            ],
            hide_index=True, width="stretch", height=420,
        )
        st.download_button(
            "Download the dataset",
            data.to_csv(index=False).encode(),
            file_name="solvents_chem21.csv",
            mime="text/csv",
        )

        st.markdown("##### Where the CHEM21 panel overruled the default ranking")
        changed = data[data["chem21_default_ranking"] != data["chem21_class"]]
        st.caption(
            f"{len(changed)} of {len(data)} solvents were reclassified by expert "
            "discussion relative to the automatic score-based ranking. These "
            "rows are the hardest for any structure-based model, because the "
            "label encodes judgement that the structure does not carry."
        )
        st.dataframe(
            changed[["name", "chem21_default_ranking", "chem21_class"]].rename(
                columns={"chem21_default_ranking": "Default (scores)",
                         "chem21_class": "After discussion"}
            ),
            hide_index=True, width="stretch",
        )

    # ----------------------------------------------------------------- about
    with tab_about:
        st.subheader("Method")

        st.info(
            "The full write-up is published as a paper: "
            "[*Which Axes of Solvent Greenness Are Learnable from Molecular "
            "Structure? A Machine-Learning Audit of the CHEM21 Solvent "
            "Selection Guide*]"
            "(https://github.com/sanjitalt626-svg/green-solvent-ml/blob/main/"
            "paper/Green_Solvent_Paper.pdf)",
            icon=":material/article:",
        )

        # Everything quoted below is read from the trained model bundle, so the
        # write-up can never drift away from the measured numbers.
        cm = bundle.get("classification_metrics") or {}
        rm = bundle.get("regression_metrics") or {}

        if cm:
            results_para = (
                f"**{bundle['classifier_name']}** performed best, at "
                f"**{cm['balanced_accuracy']:.2f} balanced accuracy** against 0.25 for "
                f"random guessing on four classes. Out-of-fold, it places "
                f"**{cm['exact_accuracy']:.0%} of solvents in exactly the right class "
                f"and {cm['within_one_class_accuracy']:.0%} within one class**. The "
                "confusion is almost entirely between adjacent classes, which is the "
                "useful failure mode: the model rarely calls a Highly Hazardous "
                "solvent Recommended."
            )
        else:
            results_para = (
                "Run `python src/pipeline.py` to generate cross-validated results."
            )

        if rm:
            pretty = {
                "score_safety": "Safety",
                "score_environment": "Environment",
                "score_worst": "Worst of three",
                "score_health": "Health",
            }
            rows = "\n".join(
                f"| {pretty[t]} | {rm[t]['r2']:+.2f} | {rm[t]['mae']:.2f} |"
                for t in pretty if t in rm
            )
            regression_table = (
                "| Sub-score | Cross-validated R2 | MAE |\n|---|---|---|\n" + rows
            )
        else:
            regression_table = "_Not yet computed._"

        st.markdown(
            f"""
#### Problem

The CHEM21 solvent selection guide classifies {len(data)} common industrial
solvents as Recommended, Problematic, Hazardous or Highly Hazardous, based on
Safety, Health and Environment sub-scores assigned by an expert panel. Any
solvent outside that list has no CHEM21 ranking. This project asks a narrow,
testable question: **how much of that classification is recoverable from
molecular structure alone?**

#### Pipeline

1. **Dataset** - all {len(data)} single-structure solvents in the CHEM21 guide,
   with their class and S/H/E sub-scores. SMILES are validated by RDKit and the
   molecular formula is emitted so every structure can be checked.
2. **Descriptors** - {len(FEATURE_NAMES)} interpretable RDKit descriptors:
   size and bulk, Crippen logP, topological polar surface area, H-bond donors
   and acceptors, flexibility, ring and aromatic counts, topological complexity,
   heteroatom composition, and functional-group counts. Nothing is tabulated or
   looked up, so the features are reproducible from SMILES alone.
3. **Classification** - seven models compared under 5-fold stratified
   cross-validation repeated 6 times, scored by balanced accuracy because the
   classes are imbalanced.
4. **Regression** - random forests on each S/H/E sub-score.
5. **Applicability domain** - Morgan (ECFP4) Tanimoto similarity to the nearest
   training solvent, with the 5th percentile of within-set nearest-neighbour
   similarity as the threshold.

#### Results

{results_para}

Sub-score regression is where the chemistry shows through:

{regression_table}

Safety is partly predictable, because flammability and volatility track
structural features that these descriptors capture. Health is **not**
predictable at all - an R2 below zero means the model does worse than
predicting the mean. That is a real finding rather than a bug: health scoring
in CHEM21 reflects carcinogenicity, mutagenicity and reprotoxicity findings
that come from toxicological testing, and those endpoints are not encoded in
bulk descriptors like molecular weight and polar surface area. A structure-only
model can triage flammability and environmental persistence; it cannot
anticipate that a particular molecule turns out to be a reprotoxin.

#### Honest limitations

- **n = {len(data)}.** This is the entire CHEM21 guide, not a sample from a
  larger corpus, and it is small for machine learning. Every figure here is a
  cross-validated estimate with a wide interval.
- **The Highly Hazardous class has 8 members.** Its per-class precision and
  recall are unstable and should not be quoted without the sample size.
- **{len(data[data['chem21_default_ranking'] != data['chem21_class']])} labels
  were set by expert discussion overruling the automatic score.** That
  judgement is not recoverable from structure, and it places a ceiling on any
  model of this kind.
- **Descriptors are 2D.** No conformers, no quantum-chemical properties, no
  measured physical data.
- The model interpolates within a chemical space of common organic solvents.
  Ionic liquids, deep eutectic solvents and supercritical fluids are outside it.

#### Reproducing this

```bash
pip install -r requirements.txt
python src/build_dataset.py   # rebuild and re-validate the dataset
python src/pipeline.py        # train, evaluate, write figures and metrics
streamlit run app/streamlit_app.py
```

Everything is seeded with `random_state=42`.

#### Source

Labels and sub-scores are from the CHEM21 solvent selection guide: D. Prat,
A. Wells, J. Hayler, H. Sneddon, C. R. McElroy, S. Abou-Shehada and P. J. Dunn,
*CHEM21 selection guide of classical- and less classical-solvents*,
**Green Chem.**, 2016, **18**, 288-296, DOI
[10.1039/C5GC01008J](https://doi.org/10.1039/C5GC01008J), as published by the
[ACS GCI Pharmaceutical Roundtable](https://learning.acsgcipr.org/guides-and-metrics/solvent-selection-guides/the-chem21-solvent-selection-guide/).
The tables are copyright the Royal Society of Chemistry.
            """
        )


if __name__ == "__main__":
    main()
