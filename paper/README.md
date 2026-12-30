# Paper

**Which Axes of Solvent Greenness Are Learnable from Molecular Structure?
A Machine-Learning Audit of the CHEM21 Solvent Selection Guide**

| File | What it is |
|---|---|
| `manuscript.md` | The manuscript, source of record |
| `Green_Solvent_Paper.pdf` | Typeset version with all 11 figures |
| `Green_Solvent_Paper.docx` | Same, editable |
| `build_manuscript.md` | Generated build input (figures inlined) |
| `extra_tests.py` | Bootstrap CIs, y-scrambling, nested CV, leave-one-family-out, learning curve, expert-override ceiling → Figs. 9, 10 |
| `cliffs.py` | Pairwise label-gap analysis and the hazard-axis panel → Fig. 11 |
| `probe2.py` | Binary "red band" probe per axis and ROGI landscape roughness |
| `results/*.json` | Raw output of the three scripts; every number in the manuscript comes from here or from `../results/metrics.json` |
| `figures/` | Figures 9–11 (Figures 1–8 are in `../results/`) |

## Reproducing

```bash
pip install -r ../requirements.txt scipy
python ../src/build_dataset.py
python ../src/pipeline.py      # Figures 1-8, results/metrics.json, the model
python extra_tests.py          # ~30 s
python cliffs.py               # ~5 s
python probe2.py               # ~8 min (450 permutation fits)
```

Every random step is seeded. The figures reported in the manuscript were
produced under scikit-learn 1.10.0, RDKit 2026.09.3 and Python 3.13, and
reproduce the original pipeline run's out-of-fold and regression numbers to all
printed digits.

## Rebuilding the PDF

```bash
pandoc build_manuscript.md -o Green_Solvent_Paper.docx --toc --toc-depth=2 \
  --resource-path=.:..:../results
libreoffice --headless --convert-to pdf Green_Solvent_Paper.docx --outdir .
```

## Before submitting anywhere

1. Verify the CHEM21 label table against the primary paper or its supplementary
   spreadsheet (see `../data/DATA_CARD.md` and Section 3.1 of the manuscript).
2. ~~Retrieve the published correction, DOI 10.1039/C5GC90049B~~ — done: it
   revises pyridine's Safety score and DME's Health score, and both already
   match in `data/solvents_chem21.csv`.
3. Fill in the author line and the "Author contributions and disclosure"
   section, including disclosure of any AI assistance in the form the receiving
   institution or journal requires.
