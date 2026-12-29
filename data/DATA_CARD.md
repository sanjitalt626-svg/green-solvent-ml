# Data card: `solvents_chem21.csv`

## What this is

76 industrial solvents, each with an expert-assigned greenness classification
and Safety / Health / Environment sub-scores, plus a validated molecular
structure.

This is the **complete CHEM21 solvent selection guide**, restricted to entries
that have a single molecular structure. It is not a sample drawn from a larger
population, so there is no larger corpus to generalise to and no held-out
test set available beyond cross-validation.

## Source and provenance

Classifications and S/H/E sub-scores are transcribed from the CHEM21 solvent
selection guide as published by the ACS Green Chemistry Institute
Pharmaceutical Roundtable:

<https://learning.acsgcipr.org/guides-and-metrics/solvent-selection-guides/the-chem21-solvent-selection-guide/>

which reproduces, with permission, tables from:

> D. Prat, A. Wells, J. Hayler, H. Sneddon, C. R. McElroy, S. Abou-Shehada and
> P. J. Dunn, "CHEM21 selection guide of classical- and less classical-solvents",
> *Green Chemistry*, 2016, **18**, 288–296. DOI: [10.1039/C5GC01008J](https://doi.org/10.1039/C5GC01008J)

The tables are copyright the Royal Society of Chemistry. Reuse beyond private
study may need the RSC's permission.

**Verify before publishing.** If you submit or publish anything based on this
dataset, check the class and score columns against the primary paper or its
supplementary spreadsheet (`https://www.rsc.org/suppdata/c5/gc/c5gc01008j/c5gc01008j1.xlsx`).
This file was built from the ACS GCI reproduction, not from the RSC file
directly, and a transcription step is a place errors enter.

## Columns

| Column | Meaning |
|---|---|
| `name` | Solvent name as given in the guide |
| `smiles` | SMILES as written in `src/build_dataset.py` |
| `canonical_smiles` | RDKit canonical form, generated at build time |
| `formula` | Molecular formula, generated at build time so structures can be checked |
| `family` | Chemical family, assigned from structure for grouping and filtering |
| `chem21_default_ranking` | Class implied by the raw S/H/E scores |
| `chem21_class` | **Class after expert discussion — this is the modelling label** |
| `greenness_rank` | 1 = Highly Hazardous … 4 = Recommended |
| `score_safety` | CHEM21 safety sub-score, 1–10 |
| `score_health` | CHEM21 health sub-score, 1–10 |
| `score_environment` | CHEM21 environment sub-score, 1–10 |
| `score_worst` | max of the three sub-scores |
| `score_sum` | sum of the three sub-scores |
| `source_doi` | 10.1039/C5GC01008J |

**Scores run 1–10 and higher is worse.** CHEM21 colour bands: 1–3 green,
4–6 amber, 7–10 red.

## Class balance

| Class | n |
|---|---|
| Recommended | 22 |
| Problematic | 31 |
| Hazardous | 15 |
| Highly Hazardous | 8 |

Majority-class baseline accuracy is 41%; random guessing over four classes is
25%.

## Structures

SMILES strings are written in `src/build_dataset.py` from each compound's
accepted structure. They are not taken from a database, so they are the most
likely place for an error in this file. Three safeguards are built in:

1. Every SMILES is parsed by RDKit at build time; the build fails if any is invalid.
2. The molecular formula is computed and written to the CSV, so each structure
   can be checked against a reference without reading SMILES by eye.
3. Duplicate canonical structures cause the build to fail.

`Xylenes (p-xylene)` is a named exception: the guide scores the isomer mixture,
and the dataset represents it with *p*-xylene. The isomers differ slightly in
descriptor space.

## What is deliberately absent

No boiling points, densities, flash points, vapour pressures or CAS numbers.
Those would have to come from a cited source to be trustworthy, and the models
in this project use computed molecular descriptors only, so they are not
needed. If you add measured properties as features, cite the source per value
and say so in this card.

## Exclusions

| Entry | Why excluded |
|---|---|
| Turpentine | Natural mixture, no single molecular structure |

## Known limitations

- **n = 76 is small for machine learning.** Cross-validated metrics have wide
  confidence intervals, and the 8-member Highly Hazardous class gives unstable
  per-class precision and recall.
- **About a fifth of labels were set by expert discussion overruling the
  automatic score-based ranking.** That judgement is not a function of
  structure, which places a ceiling on any structure-based model. The
  `chem21_default_ranking` column is kept so this effect can be studied.
- **The sub-scores are themselves expert judgements**, not physical
  measurements, and encode the regulatory position at the time of publication
  (2016). Hazard classifications change; NMP and DMF in particular have been
  subject to regulatory action since.
- **Chemical space is common organic solvents.** Ionic liquids, deep eutectic
  solvents and supercritical fluids are absent and out of domain.

## Regenerating

```bash
python src/build_dataset.py
```

Deterministic: no network access, no randomness.
