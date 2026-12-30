# Which Axes of Solvent Greenness Are Learnable from Molecular Structure?
## A Machine-Learning Audit of the CHEM21 Solvent Selection Guide

**Sanjit Siddhiram Kodebattula**

*Indus International School of Hyderabad, Hyderabad, India*

---

## Abstract

**Context.** Solvents dominate the mass balance and much of the environmental,
health and safety burden of pharmaceutical and fine-chemical manufacturing.
Industry addresses this with expert solvent selection guides, of which the
CHEM21 guide is the most widely used academic standard; it assigns each solvent
Safety, Health and Environment (S/H/E) sub-scores and a four-band greenness
class. The guide scores several dozen classical solvents plus a
set of less classical ones. Any candidate outside it is unranked, which
motivates predicting the ranking from molecular structure.

**Question.** Rather than asking only "how accurately can a model reproduce the
guide?", this study asks a sharper question: *which parts of an expert
greenness assessment are recoverable from structure at all, and why do the
others fail?*

**Methods.** Using the 76 single-structure entries of the CHEM21 guide and 28
interpretable RDKit descriptors computed from SMILES alone, seven classifiers
were compared under repeated stratified cross-validation, and random-forest
regressors were fitted to each S/H/E axis. The evaluation was then pushed past
standard practice with six diagnostics: bootstrap confidence intervals,
y-scrambling, nested cross-validation, leave-one-chemical-family-out
validation, a learning curve, and a quantitative roughness analysis (ROGI) of
each hazard landscape. An expert-override ceiling was computed directly from
the guide's own published data.

**Results.** Out-of-fold, the best classifier reaches 53.9% exact-class
accuracy (95% CI 42.1–64.5%) and 92.1% within-one-class accuracy
(85.5–97.4%), against 25% for chance and 40.8% for a majority-class baseline.
The signal is real but weak: y-scrambling gives p = 0.002 and nested
cross-validation reproduces the flat-CV estimate (0.539 vs 0.529 balanced
accuracy), ruling out selection bias as the source. Decomposed by hazard axis,
predictability is strongly unequal. Safety is partly learnable
(R² = +0.40), Environment weakly so (R² = +0.22), and Health not at all
(R² = −0.06, worse than predicting the mean). The failure is not noise: the
Health axis has the roughest property landscape of the three in both structural
and descriptor space (ROGI 0.077 / 0.271 vs 0.048 / 0.234 for Safety), is
sharply bimodal with only 15.8% of solvents in its mid-range, and contains
near-identical pairs with opposite labels — hexane and heptane differ by 0.875
Tanimoto similarity yet by five Health points. A binary probe shows the
residual signal precisely: structure can rank *which* solvents carry a severe
health hazard somewhat above chance (ROC-AUC 0.72, p = 0.027) but cannot
predict *how severe*. Finally, the guide's own expert overrides bound any
structure-based model from above: 17 of 76 final classes (22.4%) differ from
the guide's automatic score-based ranking, so even a model that reproduced
CHEM21's scoring rules perfectly would reach only 77.6% exact accuracy — and
all eight Highly Hazardous solvents are overrides, which explains why that
class is the model's weakest (recall 0.25) and why no better architecture will
fix it.

**Conclusion.** A descriptor-only model is a usable triage instrument for
flammability and environmental persistence, and is not fit to clear a solvent
as safe. More broadly, treating the model as an *instrument for auditing expert
knowledge* rather than as a predictor localises the irreducible information in
a solvent guide: it lives in the Health axis and in the expert overrides, both
of which encode toxicological evidence that no function of bulk molecular
descriptors can supply.

**Keywords:** green chemistry, solvent selection, CHEM21, QSAR, molecular
descriptors, applicability domain, negative results, landscape roughness

---

## 1. Introduction

Solvents account for the majority of the material input of a typical
pharmaceutical process and for a large share of its waste, energy demand and
occupational-exposure risk. Because that burden is set early, at route
selection, the industry has converged on *solvent selection guides*: expert
tables that score common solvents on environmental, health and safety criteria
and sort them into recommended and discouraged bands. Several exist, including
GlaxoSmithKline's guide, now covering 154 solvents [3], and the CHEM21 guide
[1], which is the most widely used in academic work because its methodology and
scores are published in full.

CHEM21 assigns each solvent three sub-scores — Safety, Health and Environment,
each on a 1–10 scale where higher is worse — derived from flash point,
autoignition behaviour and peroxide formation (Safety); the most severe GHS/CLP
H3xx hazard statement, with a boiling-point modifier (Health); and ecotoxicity,
bioaccumulation and ozone-depletion classifications (Environment). The most
stringent sub-score sets a default ranking, which the authoring panel then
reviewed, producing a final band: *Recommended*, *Problematic*, *Hazardous* or
*Highly Hazardous* [1].

The guides' strength is their authority; their weakness is coverage. A chemist
evaluating a bio-derived ester, a new ether or a designer solvent will usually
find it absent. Compiling a CHEM21 assessment for one new solvent requires
regulatory classifications and physical data that may not exist. The obvious
computational response is to learn the mapping from molecular structure to
greenness, and recent work has begun to do exactly that: Gaussian-process
regression on Morgan fingerprints reproduces GSK's composite score with
R² = 0.58 under leave-one-out validation and has been used to extrapolate
predicted scores to more than ten thousand solvents [4]; QSAR/QSPR models have
been built explicitly to extend CHEM21 beyond its own table [5]; and
transformer-enhanced transfer learning has been applied to the solvent
*descriptors* that drive substitution decisions, with Gaussian-process
uncertainty attached [6].

This study takes a deliberately different stance. Reporting an accuracy for
"predicting greenness" treats the guide as ground truth and the task as a
single learning problem. But a greenness class is a *composite of three
physically unrelated hazards* adjudicated by a human panel, and there is no
reason for the three to be equally encoded in molecular structure. The question
pursued here is therefore:

> **Which axes of an expert solvent assessment are recoverable from molecular
> structure, which are not, and what mechanism separates them?**

Answering it requires three things that a conventional benchmarking study does
not provide. First, an honest and fully reported performance estimate, with
confidence intervals and the diagnostics that distinguish real signal from
overfitting. Second, a *decomposition* of performance by hazard axis, so that a
mediocre aggregate score can be resolved into its learnable and unlearnable
parts. Third, a quantitative account of *why* the hard axis is hard, and an
explicit ceiling derived from the label-generating process itself.

The contributions are:

1. A fully reproducible, structure-only model of the CHEM21 classification with
   confidence intervals, y-scrambling, nested cross-validation and
   leave-one-family-out generalisation testing (Sections 4–5.4).
2. A decomposition showing that Safety is partly learnable, Environment weakly,
   and Health not at all, together with a landscape-roughness and
   distribution-shape analysis explaining the asymmetry (Sections 5.5–5.6).
3. A binary probe separating *detection* of a severe health hazard (ROC-AUC
   0.72) from *prediction of its magnitude* (R² < 0) — the distinction that
   decides whether such a model is safe to use (Section 5.7).
4. An expert-override ceiling computed from the guide's own published default
   rankings, which bounds every structure-based model of CHEM21 at 77.6% exact
   accuracy and explains the specific failure on the Highly Hazardous class
   (Section 5.8).
5. A documented, reproducible failure of the fingerprint applicability-domain
   test, reported rather than omitted (Section 5.9).

---

## 2. Related work

**Solvent selection guides.** CHEM21 [1] published both its scoring methodology
and the resulting tables, which is what makes the present audit possible; the
authors are explicit that "the methodology described here cannot be presented as
an expert system" and that "such a simplified system only gives a preliminary
ranking which needs to be challenged case by case" [1]. They also record that
the panel overruled the automatic ranking in specific cases — sulfolane moved
from recommended to hazardous on reproductive-toxicity grounds, methanol and
acetone moved up to recommended, pyridine and triethylamine down to hazardous on
occupational-exposure grounds [1]. Those sentences are the conceptual seed of
Section 5.8. GSK's guide [3] scores more solvents across more categories and
combines them into a single composite.

**Machine learning on greenness scores.** Datta *et al.* [4] train Gaussian
processes and fine-tuned language models on GSK's 154-solvent composite score,
reporting leave-one-out R² = 0.58, RMSE 0.82, and release predicted scores for
10,189 solvents. Abdullayev and Tobiszewski [5] develop QSAR/QSPR models
explicitly aimed at assessing solvent greenness beyond the CHEM21 guide. (The
full text of [5] was not accessible during this work; it is cited here as
closely related prior art on the same problem, and no claim is made about its
methods or results.) Kouroudis *et al.* [6] predict Hansen, Kamlet–Taft and
Gutmann descriptors with uncertainty-aware transfer learning, using hazard
codes only as a filter.

**What is missing.** All of the above aim to *extend* a guide by predicting its
scores. None asks which components of the assessment are learnable in
principle, none computes the ceiling imposed by expert adjudication of the
labels, and none separates detection of a severe hazard from prediction of its
magnitude. Those gaps define this study.

**Methodological grounding.** The validation protocol follows established QSAR
best practice — external or out-of-fold prediction rather than fitted
statistics, y-randomisation as a null model, and an explicit applicability
domain [7]. The interpretation of the Health failure draws on the activity-cliff
literature, which explains why structure-based regression fails on landscapes
where near-identical molecules carry very different labels [8], and uses the
ROGI roughness index [9] to quantify that effect per axis.

---

## 3. Data

### 3.1 Source and provenance

The dataset comprises the 76 entries of the CHEM21 solvent selection guide that
correspond to a single molecular structure. Classes and S/H/E sub-scores were
transcribed from the guide as reproduced, with permission, by the ACS Green
Chemistry Institute Pharmaceutical Roundtable [2], which reproduces the tables
of Prat *et al.* [1]. Turpentine was excluded as a natural mixture with no
single structure; the guide's entry for xylenes scores the isomer mixture and is
represented here by *p*-xylene, a documented approximation.

Three provenance points are stated plainly because they bound what this study
can claim. (i) The primary article's own methodology section applies the scoring
to 53 classical solvents; the 76 entries used here include the guide's less
classical solvents as reproduced by [2]. (ii) A published correction to the
original article exists [10]. It was retrieved and checked: it moves the
GHS flash-point boundary between H225 and H226 from 24 °C to 23 °C, and
consequently revises pyridine's Safety score from 4 to 3 and DME's Health score
from 10 to 9. Both of the affected solvents are in this dataset and both
already carry the corrected values (pyridine S = 3, DME H = 9), because the
reproduction used here [2] is post-correction. No other score in the guide is
affected. (iii) The transcription has not been checked against the
publisher's supplementary spreadsheet, which was unreachable from the working
environment. **Any downstream use should verify the label table against the
primary source.** No physical property (boiling point, density, flash point) is
taken from any source: every feature in this study is computed from structure,
which removes transcription risk from the feature matrix entirely.

### 3.2 Composition

| Class | *n* | Share |
|---|---|---|
| Recommended | 22 | 28.9% |
| Problematic | 31 | 40.8% |
| Hazardous | 15 | 19.7% |
| Highly Hazardous | 8 | 10.5% |

Chance accuracy over four classes is 25%; the majority-class baseline is 40.8%.
The 76 solvents span 26 chemical families, the largest being ethers, alcohols
and esters (10 each), followed by alkanes and ketones (5 each). Several families
are singletons, which matters for Section 5.4.

The three sub-score distributions are not alike, and the difference is central
to the results:

| Axis | ≤ 3 (green band) | 4–6 (amber) | ≥ 7 (red band) | SD | Distinct values |
|---|---|---|---|---|---|
| Safety | 46.1% | 39.5% | 14.5% | 2.43 | 10 |
| Health | 56.6% | **15.8%** | 27.6% | 2.72 | 9 |
| Environment | 42.1% | 26.3% | 31.6% | 1.84 | **5** |

Health is sharply bimodal with a near-empty middle, and Environment takes only
five distinct values (1, 3, 5, 7, 10) across all 76 solvents. These are rule
outputs, not measured continua — a fact that Section 5.6 shows is the proximate
cause of the Health regression's failure.

### 3.3 Structures

SMILES strings were written from each compound's accepted structure rather than
pulled from a database, which makes them the dataset's most likely error source.
Three safeguards are enforced at build time: every SMILES must parse under
RDKit or the build fails; the molecular formula is computed and written to the
CSV so each structure can be checked against a reference without reading SMILES
by eye; and duplicate canonical structures abort the build. The published data
card records provenance, columns and limitations in full.

---

## 4. Methods

### 4.1 Features

Twenty-eight interpretable descriptors are computed per molecule with RDKit,
chosen to span the physical axes a chemical engineer would reason about rather
than to maximise dimensionality: size and bulk (molecular weight, heavy-atom
count, Labute ASA, molar refractivity); lipophilicity (Crippen log *P*);
polarity and hydrogen bonding (TPSA, donors, acceptors); flexibility and shape
(rotatable bonds, fraction sp³, ring and aromatic-ring counts); topological
complexity (Bertz CT, Hall–Kier α, κ2, χ1v); heteroatom composition (total
heteroatoms, halogens, N, O, S); functional-group counts by SMARTS (carbonyl,
ether oxygen, alcohol, nitro, amide); and two size-normalised ratios
(TPSA/MW, heteroatom fraction). With *n* = 76 and *p* = 28 the ratio is
unfavourable, which is why every model is scaled and regularised and why the
diagnostics of Sections 5.4 and 5.6 are reported.

A single `descriptors.py` module is shared by the research pipeline and the
deployed application, so a molecule is featurised identically in both and the
served model cannot silently diverge from the evaluated one.

### 4.2 Models and protocol

Seven classifiers — a majority-class baseline, logistic regression,
*k*-nearest neighbours, an RBF support-vector machine, random forest, extra
trees and gradient boosting — were compared under 5-fold stratified
cross-validation repeated 6 times (30 fits each), scored primarily by
**balanced accuracy** because of the class imbalance. Class weights were set to
`balanced` where the estimator supports it. Each S/H/E sub-score, and the
worst-of-three, was regressed with a 800-tree random forest under 5-fold
cross-validation. All models are wrapped in a standardisation pipeline fitted
inside each fold.

Reported out-of-fold predictions come from a single 5-fold pass
(`cross_val_predict`), so each prediction is made by a model that never saw
that solvent. Two accuracy figures are reported throughout and neither is
suppressed: a single out-of-fold pass and the 30-fit model-selection mean. They
differ, and both are given.

### 4.3 Diagnostics beyond standard practice

- **Bootstrap confidence intervals.** 2,000 bootstrap resamples of the
  out-of-fold predictions, percentile method.
- **Y-scrambling.** 500 label permutations, each re-evaluated under the full
  5-fold × 3-repeat protocol, giving an empirical null distribution for
  balanced accuracy and a permutation *p*-value.
- **Nested cross-validation.** Hyperparameters (*k* and the weighting scheme)
  selected by grid search in an inner 5-fold loop, scored in an outer
  5-fold × 3-repeat loop, to test whether the headline figure is inflated by
  model selection on the same data.
- **Leave-one-chemical-family-out.** Each of the 10 families with at least three
  members is held out entirely, so the model must generalise to a chemistry it
  has never seen — a far harder and more realistic test than random splitting.
- **Learning curve.** Balanced accuracy under stratified subsampling at 23, 35,
  46, 56, 69 and 76 solvents, to distinguish a data-limited from a
  signal-limited problem.
- **Landscape roughness.** The ROGI index [9] computed per axis on both ECFP4
  Tanimoto distance and standardised-descriptor Euclidean distance.
- **Pairwise label-gap analysis.** All 2,850 solvent pairs, relating structural
  similarity to sub-score difference.
- **Applicability domain.** Morgan (ECFP4) Tanimoto similarity to the nearest
  training solvent, with the 5th percentile of the training set's own
  nearest-neighbour distribution as the threshold.

### 4.4 Reproducibility

Every stochastic step is seeded (`random_state = 42`). The dataset build is
deterministic and needs no network access. All figures and metrics are
regenerated by two commands and written to `results/metrics.json`, which the
deployed application reads at runtime so that no number in the application is
hard-coded. The numbers in Section 5 were produced under scikit-learn 1.10.0,
RDKit 2026.09.3 and NumPy on Python 3.13, and reproduce the original run's
out-of-fold and regression figures to all printed digits — a cross-version
reproduction, not merely a re-run of the same environment.

---

## 5. Results

### 5.1 Chemical space

The first two principal components of the standardised descriptor matrix
explain only 47.7% of the variance (27.0% and 20.7%), nine components are
needed for 90%, and the four greenness classes overlap heavily in that
projection (Fig. 3). The overlap can be quantified: the mean silhouette
coefficient of the greenness classes in the standardised descriptor space is
**−0.049**, i.e. no cluster structure at all, while the same coefficient
computed for chemical family is **+0.229**. Descriptor space is organised by
chemistry, not by greenness — ethers sit with ethers, esters with esters,
regardless of band. This is the first indication that the label is not a smooth
function of position in descriptor space, and it is why no model in Section 5.2
separates the classes cleanly.

### 5.2 Model comparison

| Model | Balanced accuracy (mean ± SD) | Accuracy | Macro F1 |
|---|---|---|---|
| *k*-Nearest Neighbours | **0.529 ± 0.149** | 0.587 | 0.509 |
| Logistic Regression | 0.522 ± 0.111 | 0.557 | 0.482 |
| Extra Trees | 0.503 ± 0.132 | 0.567 | 0.477 |
| Gradient Boosting | 0.469 ± 0.128 | 0.534 | 0.441 |
| Random Forest | 0.462 ± 0.111 | 0.533 | 0.440 |
| SVM (RBF) | 0.409 ± 0.085 | 0.536 | 0.369 |
| Baseline (most frequent) | 0.250 ± 0.000 | 0.408 | 0.145 |

*(5-fold stratified CV × 6 repeats, n = 76.)*

Every real model beats the baseline, and the top three are separated by less
than one standard deviation. **Which model "wins" is not a finding of this
study**: the ordering of the leading three moves with the random seed, and the
standard deviations (0.11–0.15) are an order of magnitude larger than the gaps
between them. Reporting a single winner at this sample size would be an
artefact. *k*-Nearest neighbours is carried forward for detailed analysis
because it topped the comparison under the fixed seed, not because it is
established as superior.

### 5.3 Out-of-fold performance and error structure

| Metric | Value | 95% CI (bootstrap) |
|---|---|---|
| Exact-class accuracy | 0.539 | 0.421 – 0.645 |
| Within-one-class accuracy | 0.921 | 0.855 – 0.974 |
| Balanced accuracy | 0.485 | 0.361 – 0.609 |

Per class:

| Class | *n* | Precision | Recall | F1 |
|---|---|---|---|---|
| Highly Hazardous | 8 | 0.67 | **0.25** | 0.36 |
| Hazardous | 15 | 0.46 | 0.40 | 0.43 |
| Problematic | 31 | 0.57 | 0.52 | 0.54 |
| Recommended | 22 | 0.53 | 0.77 | 0.63 |

The confidence intervals are wide, as they must be at *n* = 76, and they are
reported rather than a single point estimate. The structure of the errors
matters more than their count. Because the four classes are ordered, errors can
be scored by distance: 92.1% of predictions are within one band, so the model
is mostly wrong by one step rather than catastrophically. Three of the 23
solvents that CHEM21 ranks Hazardous or Highly Hazardous (13.0%) were
nevertheless predicted *Recommended*, one of them from the Highly Hazardous
class. **A 13% rate of calling a hazardous solvent recommended disqualifies the
model from any clearance role**, however favourable the aggregate accuracy
looks. This figure, not the headline accuracy, is the one that governs
deployment.

**Which descriptors carry the signal.** Permutation importance (Fig. 6),
measured as the drop in balanced accuracy when a feature is shuffled, puts
ether-oxygen count first (0.167 ± 0.034), followed by rotatable bonds (0.140),
ring count (0.139), total oxygen count (0.134), heteroatom count (0.131),
Crippen log *P* (0.127) and TPSA (0.126). Two points are worth drawing out.
First, the ranking is chemically sensible in a way that validates the model
independently of its accuracy: CHEM21's Safety score explicitly adds a penalty
for peroxide-forming solvents (EUH019) [1], and peroxide formation is a
property of ether oxygens — the model has recovered a scoring rule from the
labels alone. Polarity and lipophilicity descriptors follow, which is what the
partitioning-driven Environment criteria would predict. Second, the importances
are flat and the descriptors are correlated (Fig. 2), so importance is split
across groups of redundant features; the ordering within the leading block
should not be over-read.

### 5.4 The signal is real, weak, and not an artefact of model selection

Three diagnostics bear on whether 54% exact accuracy means anything at this
sample size.

**Y-scrambling.** Across 500 label permutations, the null distribution of
balanced accuracy is centred at 0.254 ± 0.050 with a 95th percentile of 0.341,
against an observed 0.553 (Fig. 9). The permutation *p*-value is 0.002. The
model is learning a real structure–greenness relationship, not memorising
noise.

**Nested cross-validation.** Selecting *k* and the weighting scheme inside an
inner loop and scoring in an outer loop gives balanced accuracy 0.539 ± 0.111,
statistically indistinguishable from the flat-CV 0.529 ± 0.149. The headline
number is therefore not inflated by hyperparameter selection on the evaluation
data — a check that is frequently omitted and frequently should not be.

**Learning curve.** Balanced accuracy rises monotonically from 0.353 at 23
training solvents to 0.489 at 76 and has not flattened (Fig. 10). The problem
is still data-limited at the size of the entire published guide, which is a
quantitative argument for the merger of CHEM21 with the GSK and Pfizer guides
rather than for a more elaborate model.

**Generalisation across chemistry.** Under leave-one-chemical-family-out
validation on the 58 solvents in families of three or more, exact accuracy falls
from 0.621 (random folds, same subset) to 0.448, within-one accuracy to 0.810,
and balanced accuracy to 0.325. The model interpolates within a
family far better than it extrapolates to a new one. Since extrapolating to new
chemistry is precisely the use case that motivates the work, this gap — not the
random-split number — is the honest estimate of field performance, and it is
reported as such.

### 5.5 Decomposition by hazard axis: the central result

| Target | Out-of-fold R² | MAE | MAE of mean-baseline | Target SD |
|---|---|---|---|---|
| Safety | **+0.40** | 1.29 | 1.91 | 2.43 |
| Environment | +0.22 | 1.34 | 1.57 | 1.84 |
| Worst-of-three | +0.13 | 1.47 | 1.67 | 2.01 |
| Health | **−0.06** | 2.20 | 2.35 | 2.72 |

The composite class accuracy of Section 5.3 conceals a strong asymmetry
(Fig. 11a). Safety — governed by flash point, autoignition and peroxide
formation, all of which are consequences of molecular size, polarity and
functional group — is partly predictable, cutting mean absolute error by a
third against the mean-prediction baseline. Environment is weakly predictable.
Health, governed by GHS carcinogenicity, mutagenicity and reproductive-toxicity
classifications, is **not predictable at all**: a negative R² means the model
does worse than predicting the training mean for every solvent.

This ordering is chemically coherent and is the study's principal finding. The
information content of an expert greenness assessment is not uniformly
distributed over its axes: the physics-driven axis is partly encoded in
structure, and the toxicology-driven axis is not.

### 5.6 Why Health fails: roughness, bimodality and label discontinuity

Three independent analyses converge on a mechanism.

**The landscape is roughest on the Health axis.** The ROGI roughness index [9]
is highest for Health in both representations — 0.077 against 0.048 for Safety
and Environment under ECFP4 Tanimoto distance, and 0.271 against 0.234 and
0.179 under standardised-descriptor Euclidean distance. Rough landscapes, where
near neighbours carry different labels, are quantifiably harder to model, and
Health is the roughest of the three. (ROGI normalises the property range, so it
does not cleanly separate Safety from Environment here, and the index's authors
caution that small samples and label noise bias it; the result is used only for
the ordering it supports.)

**The distribution has an empty middle.** Only 15.8% of solvents score 4–6 on
Health, against 56.6% at ≤ 3 and 27.6% at ≥ 7 (Section 3.2). A least-squares
regressor facing an unresolvable case hedges towards the conditional mean,
which on this axis lands in a region where almost no solvent actually sits, and
pays a squared penalty at both modes. That is exactly the observed failure
pattern: benzene (true 10) is predicted 4.0, sulfolane (9) 3.0,
2-methoxyethanol (9) 3.3, while DMSO (1) is predicted 6.9 and water (1) 6.1.
The eight largest errors are all of this form — the model compresses a bimodal
rule output toward its unoccupied centre.

| Solvent | True Health | Predicted | Error |
|---|---|---|---|
| 1,3-Propanediol | 1 | 7.45 | +6.45 |
| Benzene | 10 | 4.01 | −5.99 |
| Sulfolane | 9 | 3.01 | −5.99 |
| DMSO | 1 | 6.86 | +5.86 |
| Tetrahydrofurfuryl alcohol | 9 | 3.24 | −5.76 |
| 2-Methoxyethanol | 9 | 3.26 | −5.74 |
| Water | 1 | 6.14 | +5.14 |
| Pyridine | 2 | 6.89 | +4.89 |

**Near-identical molecules carry opposite labels.** Across all 2,850 solvent
pairs, structural similarity does constrain the labels on average: mean
|Δ Health| falls from 3.0 over all pairs to 1.87 among the 30 pairs with
Tanimoto ≥ 0.5 (Fig. 11b), and the same contraction occurs for Safety (2.70 to
1.80) and Environment (2.00 to 1.47). Similarity is therefore informative — the
model's above-chance performance has to come from somewhere. But the residual
discontinuities on the Health axis are severe and concentrated exactly where
they do most damage. Hexane and heptane share 0.875 Tanimoto similarity and
differ by five Health points (7 vs 2), because *n*-hexane carries a
reprotoxicity and neurotoxicity classification that its next homologue does
not. Hexane and pentane differ by four. Toluene and *p*-xylene differ by four.
NMP and DMPU, structurally close cyclic ureas/lactams, differ by three. These
are activity cliffs in the classical sense [8]: one methylene changes a
regulatory classification, and no function of bulk descriptors can represent a
step change of that kind.

The mechanism, then, is not that Health is noisy. It is that the Health score
is a *threshold function of toxicological evidence* — evidence obtained by
testing, not derivable from structure — projected onto a discrete scale.

### 5.7 Detection versus magnitude: what residual health signal exists

A negative R² invites the overstatement "structure says nothing about health
hazard". A binary probe shows that would be wrong, and shows precisely what the
model can and cannot do. Trained to flag the red band (score ≥ 7) rather than
to predict the value, a random forest reaches out-of-fold ROC-AUC 0.72 for
Health (*n* = 21 positives, permutation null 0.498 ± 0.107, *p* = 0.027),
against 0.77 for Safety (*p* = 0.013) and 0.81 for Environment (*p* = 0.007).

The distinction is operationally decisive:

- **Ranking.** Structure carries enough signal to put severe-health-hazard
  solvents above benign ones in a ranked list more often than chance — useful
  for ordering a screening queue.
- **Magnitude.** Structure does not support predicting *how* severe, and the
  errors on the extreme cases are the largest in the dataset.
- **Clearance.** With AUC 0.72 and 21 positives, the false-negative rate at any
  usable threshold is far too high to certify a solvent as safe.

Reporting only R² would have hidden the first point; reporting only AUC would
have hidden the third.

### 5.8 The expert-override ceiling

The guide itself bounds what any structure-based model can achieve, and this
can be computed directly rather than argued. CHEM21 publishes both the default
ranking implied by the raw sub-scores and the final class set by the panel [1].
They disagree for **17 of 76 solvents (22.4%)**. Treating the default ranking as
a predictor of the final class gives:

| "Model" | Exact accuracy | Within-one | Balanced accuracy |
|---|---|---|---|
| CHEM21 default ranking (rules only) | 0.776 | 0.974 | 0.642 |
| *k*-NN on descriptors (this work) | 0.539 | 0.921 | 0.485 |

So a hypothetical model that learned CHEM21's scoring rules *perfectly* — that
is, predicted every sub-score exactly and applied the most-stringent-criterion
rule — would still reach only 77.6% exact accuracy, because the remaining 22.4%
was decided by expert discussion. **77.6% is the ceiling, not 100%**, and the
model reported here closes roughly a third of the gap between the
majority-class baseline (40.8%) and that ceiling (13.1 of 36.8 percentage
points).

The overrides are not distributed at random across the classes:

| Final class | Members | Overridden from default |
|---|---|---|
| Highly Hazardous | 8 | **8 (100%)** |
| Hazardous | 15 | 3 |
| Problematic | 31 | 3 |
| Recommended | 22 | 3 |

Every single Highly Hazardous solvent reached that band by expert override
rather than by its score. This explains, mechanistically, the model's worst
per-class result — recall 0.25 on Highly Hazardous (Section 5.3) — and it
predicts that no change of architecture, feature set or sample size will repair
it. The class is defined by information that is not in the features, and the
panel's reasons (occupational exposure limits, reproductive-toxicity concerns,
scale-up judgement [1]) are exactly the sort of evidence a descriptor cannot
carry. The appropriate response is not a better model but a different label: the
`chem21_default_ranking` column is retained in the dataset so the rule-governed
and the adjudicated parts of the task can be studied separately.

### 5.9 Applicability domain, including where it fails

Each prediction is accompanied by the query's maximum ECFP4 Tanimoto similarity
to the training set. Within the training set itself the median
nearest-neighbour similarity is 0.41, and the 5th percentile, 0.167, is used as
the out-of-domain threshold (Fig. 8). The deployed application refuses to
present a prediction as reliable below it.

The test is reported here together with a case it gets wrong. It correctly
rejects perfluorohexane, which has no close analogue among the 76. It
*accepts* a 1-butyl-3-methylimidazolium cation at 0.25 similarity to hexane,
which the butyl chain alone is enough to produce. A charged heterocyclic ionic
liquid is far outside the chemistry of this dataset, and a fingerprint test that
sees a shared alkyl substructure cannot tell. A descriptor-space distance
criterion, plus an explicit rule excluding charged species, is needed alongside
the fingerprint test; this is stated as an open weakness rather than left for a
user to discover.

---

## 6. Discussion

**What the model is for.** The results support a narrow, defensible use: ranking
candidate solvents for flammability and environmental-persistence concerns
within families the dataset already covers, to order a screening queue. They do
not support clearing a solvent as safe, and the 13% rate of calling a
CHEM21-hazardous solvent *Recommended* (Section 5.3) is the reason. Published
in a tool, a prediction carries an implicit claim of reliability, so the
application reads its metrics from the trained model bundle, displays the
within-one-class accuracy alongside the exact figure, and states an
applicability-domain verdict with every prediction.

**The model as an instrument.** The more durable result is methodological.
Treating a weak model as a measuring device rather than a product turns a
mediocre 54% accuracy into a localisation of information: the Safety axis is
partly a function of structure, the Health axis is not, and 22.4% of the final
labels were set by human judgement that no feature set contains. Had this study
reported only an aggregate accuracy, all three facts would have been invisible,
and the natural next step would have been to try a graph neural network — which
this analysis predicts would fail in the same places, because the obstruction is
in the labels rather than in the model class.

**Implications for extending solvent guides.** The practical reading for green
chemistry is that the three axes should be extrapolated differently. Safety and
Environment sub-scores for an uncovered solvent can reasonably be estimated from
structure as a provisional triage, flagged as provisional. Health cannot: it
requires the GHS classification, which requires toxicological data. A guide
extension pipeline should therefore be *asymmetric* — predict S and E, and
demand measured or regulatory H — rather than predicting a composite score that
silently averages a learnable axis with an unlearnable one. This is a concrete
criticism of composite-score prediction, including of the approach that scores
best in the literature [4]: a composite R² can look respectable while the
component that most protects people is the one carrying no signal.

**Why more data, not a bigger model.** The learning curve has not plateaued at
*n* = 76 (Section 5.4), and the leave-one-family-out gap shows the limitation is
coverage of chemistry rather than capacity. Merging CHEM21 with GSK's
154-solvent guide [3] and the Pfizer guide, reconciled onto a common scale, is
the single highest-value next step, and would simultaneously permit a genuine
held-out test set — which 76 solvents cannot support.

---

## 7. Limitations

Stated in full, because several of them bound the conclusions above.

1. **Sample size.** *n* = 76 is the entire published guide, not a sample from a
   larger population. All intervals are wide; the Highly Hazardous class has
   eight members, and its per-class figures should never be quoted without that.
2. **No external test set.** With 76 solvents, every figure is
   cross-validated. Cross-validation is not an external test, and the
   leave-one-family-out result (Section 5.4) should be read as the better proxy
   for field performance.
3. **Label provenance only partly verified.** See Section 3.1: the
   transcription comes from an authorised reproduction [2] and has not been
   checked against the publisher's supplementary spreadsheet, which was
   unreachable from the working environment. The published correction [10] *was*
   retrieved, and the two scores it revises already match in this dataset.
4. **Labels are a 2016 regulatory snapshot.** Hazard classifications change;
   NMP and DMF in particular have been subject to regulatory action since.
5. **2D descriptors only.** No conformers, no quantum-chemical properties, no
   measured physical data. Adding flash point and vapour pressure as cited
   features would likely improve the Safety axis specifically.
6. **The applicability-domain test has a known failure mode** (Section 5.9).
7. **Model identity is not a result.** The top three classifiers are within one
   standard deviation and reorder with the seed.
8. **ROGI caveats.** The index depends on representation and distance metric and
   is biased by small samples and label noise; it is used here only for the
   per-axis ordering it supports, not as a precise quantity.
9. **Screening, not assessment.** Nothing here replaces a CHEM21 evaluation, a
   safety data sheet or a regulatory review.

---

## 8. Conclusions

1. From molecular structure alone, the CHEM21 greenness class is recoverable at
   53.9% exact and 92.1% within-one-class accuracy out-of-fold, against 40.8%
   for a majority-class baseline. The signal is real (y-scrambling
   *p* = 0.002) and is not an artefact of model selection (nested CV 0.539 vs
   flat 0.529), but it is weak, and it degrades to 44.8% when generalisation to
   an unseen chemical family is required.
2. Predictability is strongly unequal across the hazard axes. Safety is partly
   learnable (R² = +0.40), Environment weakly (+0.22), Health not at all
   (−0.06).
3. The Health failure has an identifiable mechanism rather than being noise: the
   roughest landscape of the three axes (ROGI 0.077/0.271), a bimodal
   distribution with only 15.8% of solvents in its mid-range, and activity-cliff
   label discontinuities such as hexane and heptane differing by five Health
   points at 0.875 Tanimoto similarity.
4. Structure can *detect* a severe health hazard somewhat above chance
   (ROC-AUC 0.72, *p* = 0.027) while being unable to predict its *magnitude*.
   The distinction determines that such a model may order a screening queue but
   may never clear a solvent as safe — a conclusion reinforced by the 13% rate
   at which CHEM21-hazardous solvents were predicted Recommended.
5. Expert adjudication caps the task: 22.4% of final classes override the
   guide's own rule-based ranking, bounding any structure-based model at 77.6%
   exact accuracy, and all eight Highly Hazardous solvents are overrides, which
   accounts for the model's 0.25 recall on that class and predicts that no
   change of architecture will fix it.

The broader conclusion is that a weak model, fully diagnosed, is more
informative than a strong model reported as a number. The audit localises the
irreducible content of an expert solvent guide in its Health axis and its
expert overrides — the two places where human toxicological judgement, and not
molecular structure, is doing the work.

---

## Data, code and reproducibility

All code, data, figures and the trained model are available at
<https://github.com/sanjitalt626-svg/green-solvent-ml>, and an interactive
screening application is deployed at
<https://green-solvent-ml-4upafm4k8d8nrti9yz9asd.streamlit.app/>.

The full study is regenerated by:

```bash
pip install -r requirements.txt
python src/build_dataset.py   # deterministic, no network access
python src/pipeline.py        # writes results/ and models/
```

Figures 1–8 and `results/metrics.json` are produced by `src/pipeline.py`;
Figures 9–11 and the diagnostics of Sections 5.4–5.7 by the scripts in
`paper/`. Every random step is seeded. The reported numbers reproduce across
library versions (Section 4.4). The CHEM21 tables are copyright the Royal
Society of Chemistry; reuse beyond private study may require permission.

## Author contributions and disclosure

Sanjit Siddhiram Kodebattula conceived the study, directed the work and is
responsible for its content.

*AI assistance: code, analysis, figures and draft were produced with Claude
(Anthropic), directed by the author.*

---

## References

[1] D. Prat, A. Wells, J. Hayler, H. Sneddon, C. R. McElroy, S. Abou-Shehada
and P. J. Dunn, "CHEM21 selection guide of classical- and less
classical-solvents", *Green Chemistry*, 2016, **18**, 288–296. DOI:
[10.1039/C5GC01008J](https://doi.org/10.1039/C5GC01008J)

[2] ACS Green Chemistry Institute Pharmaceutical Roundtable, "The CHEM21
solvent selection guide", reproducing the tables of [1] with permission.
<https://learning.acsgcipr.org/guides-and-metrics/solvent-selection-guides/the-chem21-solvent-selection-guide/>

[3] C. M. Alder, J. D. Hayler, R. K. Henderson, A. M. Redman, L. Shukla,
L. E. Shuster and H. F. Sneddon, "Updating and further expanding GSK's solvent
sustainability guide", *Green Chemistry*, 2016. DOI:
[10.1039/C6GC00611F](https://doi.org/10.1039/C6GC00611F)

[4] R. Datta, J. Nistane, A. Sose, H. Sahu and R. Ramprasad, "Machine Learning
for Green Solvents: Assessment, Selection and Substitution", *Advanced
Science*, 2025, e16851. DOI:
[10.1002/advs.202516851](https://doi.org/10.1002/advs.202516851)

[5] R. Abdullayev and M. Tobiszewski, "Development of Quantitative
Structure–Activity Relationship/Quantitative Structure–Property Relationship
Models for Assessing the Greenness of Solvents Beyond the CHEM21 Solvent
Selection Guide", *ChemSusChem*, 2026. DOI:
[10.1002/cssc.71273](https://doi.org/10.1002/cssc.71273)
*(Full text not accessible to the author at the time of writing; cited as
related prior art on the same problem.)*

[6] I. Kouroudis, S. Ternes, Z. Gu, G. A. Siddiqui, M. Ustinova, A. Lembo,
A. Gagliardi and A. Di Carlo, "A green solvent screening tool for emerging
materials via uncertainty aware, transformer enhanced transfer learning",
arXiv:2606.13060.

[7] A. Tropsha, "Best Practices for QSAR Model Development, Validation, and
Exploitation", *Molecular Informatics*, 2010.

[8] G. M. Maggiora, "On outliers and activity cliffs — why QSAR often
disappoints", *Journal of Chemical Information and Modeling*, 2006.

[9] M. Aldeghi, D. E. Graff, N. Frey, J. A. Morrone, E. O. Pyzer-Knapp,
K. E. Jordan and C. W. Coley, "Roughness of Molecular Property Landscapes and
Its Impact on Modellability", arXiv:2207.09250.

[10] D. Prat, A. Wells, J. Hayler, H. Sneddon, C. R. McElroy, S. Abou-Shehada
and P. J. Dunn, "Correction: CHEM21 selection guide of classical- and less
classical-solvents", *Green Chemistry*, 2015, **17**, 4848. DOI:
[10.1039/C5GC90049B](https://doi.org/10.1039/C5GC90049B)
*(Retrieved and checked against the dataset; see Section 3.1.)*

---

## Figures

![**Fig. 1** — Class distribution of the 76 CHEM21 solvents.](../results/fig1_class_balance.png)

![**Fig. 2** — Descriptor correlation matrix for the 28 computed features.](../results/fig2_descriptor_correlation.png)

![**Fig. 3** — Descriptor space (PCA) and scree plot. PC1 + PC2 explain 47.7% of the variance; the greenness classes overlap heavily.](../results/fig3_pca.png)

![**Fig. 4** — Model comparison: balanced accuracy under 5-fold CV x 6 repeats, with standard deviations. The top three models are within one SD of each other.](../results/fig4_model_comparison.png)

![**Fig. 5** — Out-of-fold confusion matrix. Errors concentrate next to the diagonal: 92.1% of predictions are within one class.](../results/fig5_confusion_matrix.png)

![**Fig. 6** — Permutation importance of descriptors, measured as the drop in balanced accuracy when a feature is shuffled.](../results/fig6_descriptor_importance.png)

![**Fig. 7** — Out-of-fold predicted versus actual CHEM21 sub-scores. Health (R2 = -0.06) shows the characteristic compression toward the mean.](../results/fig7_subscore_regression.png)

![**Fig. 8** — Applicability domain: distribution of nearest-neighbour ECFP4 Tanimoto similarity within the training set, with the 5th-percentile threshold.](../results/fig8_applicability_domain.png)

![**Fig. 9** — Y-scrambling: null distribution of balanced accuracy over 500 label permutations against the observed value (p = 0.002).](figures/fig9_y_scrambling.png)

![**Fig. 10** — Learning curve from 23 to 76 training solvents. Performance has not plateaued at the size of the entire published guide.](figures/fig10_learning_curve.png)

![**Fig. 11** — (a) Out-of-fold R2 by CHEM21 hazard axis. (b) Absolute sub-score difference against ECFP4 Tanimoto similarity for all 2,850 solvent pairs.](figures/fig11_axis_and_cliffs.png)
