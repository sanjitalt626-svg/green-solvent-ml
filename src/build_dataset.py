"""
build_dataset.py
================
Builds `data/solvents_chem21.csv` from the CHEM21 solvent selection guide.

PROVENANCE
----------
Classifications (default ranking, ranking-after-discussion) and the
Safety / Health / Environment (S/H/E) sub-scores below are transcribed from the
CHEM21 solvent selection guide as published by the ACS Green Chemistry
Institute Pharmaceutical Roundtable:

    https://learning.acsgcipr.org/guides-and-metrics/solvent-selection-guides/the-chem21-solvent-selection-guide/

which reproduces, with permission, Tables from:

    D. Prat, A. Wells, J. Hayler, H. Sneddon, C. R. McElroy, S. Abou-Shehada
    and P. J. Dunn, "CHEM21 selection guide of classical- and less classical-
    solvents", Green Chem., 2016, 18, 288-296. DOI: 10.1039/C5GC01008J

S/H/E scores run 1-10; HIGHER IS WORSE. Bands used by CHEM21: 1-3 green,
4-6 amber, 7-10 red.

SMILES strings are written here from each compound's accepted structure and are
validated at build time by RDKit (parse + canonicalisation + molecular formula
is emitted into the CSV so every structure can be checked independently).

NOT included, deliberately: boiling points, densities, flash points and CAS
numbers. Those are not in this script because they were not taken from a
source, and this project does not need them -- the models use computed
molecular descriptors only. See data/DATA_CARD.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

SOURCE_URL = (
    "https://learning.acsgcipr.org/guides-and-metrics/solvent-selection-guides/"
    "the-chem21-solvent-selection-guide/"
)
SOURCE_DOI = "10.1039/C5GC01008J"

# name, smiles, family, default_ranking, chem21_class (after discussion), S, H, E
RAW: list[tuple[str, str, str, str, str, int, int, int]] = [
    ("Water", "O", "water", "Recommended", "Recommended", 1, 1, 1),
    ("Methanol", "CO", "alcohol", "Problematic", "Recommended", 4, 7, 5),
    ("Ethanol", "CCO", "alcohol", "Recommended", "Recommended", 4, 3, 3),
    ("n-Propanol", "CCCO", "alcohol", "Problematic", "Problematic", 4, 4, 3),
    ("Isopropanol", "CC(C)O", "alcohol", "Recommended", "Recommended", 4, 3, 3),
    ("n-Butanol", "CCCCO", "alcohol", "Recommended", "Recommended", 3, 4, 3),
    ("Isobutanol", "CC(C)CO", "alcohol", "Recommended", "Recommended", 3, 4, 3),
    ("t-Butanol", "CC(C)(C)O", "alcohol", "Recommended", "Recommended", 4, 3, 3),
    ("Isoamyl alcohol", "CC(C)CCO", "alcohol", "Recommended", "Recommended", 3, 2, 3),
    ("Benzyl alcohol", "OCc1ccccc1", "alcohol", "Problematic", "Problematic", 1, 2, 7),
    ("Ethylene glycol", "OCCO", "diol", "Recommended", "Recommended", 1, 2, 5),
    ("1,3-Propanediol", "OCCCO", "diol", "Problematic", "Problematic", 1, 1, 7),
    ("Glycerol", "OCC(O)CO", "polyol", "Problematic", "Problematic", 1, 1, 7),
    ("Acetone", "CC(C)=O", "ketone", "Problematic", "Recommended", 5, 3, 5),
    ("MEK", "CCC(C)=O", "ketone", "Recommended", "Recommended", 5, 3, 3),
    ("MIBK", "CC(C)CC(C)=O", "ketone", "Recommended", "Recommended", 4, 2, 3),
    ("Cyclohexanone", "O=C1CCCCC1", "ketone", "Recommended", "Problematic", 3, 2, 5),
    ("Methyl acetate", "COC(C)=O", "ester", "Problematic", "Problematic", 5, 3, 5),
    ("Ethyl acetate", "CCOC(C)=O", "ester", "Recommended", "Recommended", 5, 3, 3),
    ("n-Propyl acetate", "CCCOC(C)=O", "ester", "Recommended", "Recommended", 4, 2, 3),
    ("Isopropyl acetate", "CC(C)OC(C)=O", "ester", "Recommended", "Recommended", 4, 2, 3),
    ("n-Butyl acetate", "CCCCOC(C)=O", "ester", "Recommended", "Recommended", 4, 2, 3),
    ("Isobutyl acetate", "CC(C)COC(C)=O", "ester", "Recommended", "Recommended", 4, 2, 3),
    ("Isoamyl acetate", "CC(C)CCOC(C)=O", "ester", "Recommended", "Recommended", 3, 1, 5),
    ("gamma-Valerolactone", "CC1CCC(=O)O1", "lactone", "Problematic", "Problematic", 1, 5, 7),
    ("Glycol diacetate", "CC(=O)OCCOC(C)=O", "ester", "Recommended", "Recommended", 1, 1, 5),
    ("Diethyl succinate", "CCOC(=O)CCC(=O)OCC", "ester", "Problematic", "Problematic", 1, 5, 7),
    ("Diethyl ether", "CCOCC", "ether", "Hazardous", "Highly Hazardous", 10, 3, 7),
    ("Diisopropyl ether", "CC(C)OC(C)C", "ether", "Hazardous", "Hazardous", 9, 3, 5),
    ("MTBE", "COC(C)(C)C", "ether", "Hazardous", "Hazardous", 8, 3, 5),
    ("ETBE", "CCOC(C)(C)C", "ether", "Problematic", "Problematic", 7, 3, 3),
    ("TAME", "CCC(C)(C)OC", "ether", "Recommended", "Recommended", 6, 2, 3),
    ("CPME", "COC1CCCC1", "ether", "Problematic", "Problematic", 7, 2, 5),
    ("THF", "C1CCOC1", "ether", "Problematic", "Problematic", 6, 7, 5),
    ("2-Me-THF", "CC1CCCO1", "ether", "Problematic", "Problematic", 6, 5, 3),
    ("1,4-Dioxane", "C1COCCO1", "ether", "Problematic", "Hazardous", 7, 6, 3),
    ("Anisole", "COc1ccccc1", "aryl ether", "Problematic", "Recommended", 4, 1, 5),
    ("DME", "COCCOC", "ether", "Hazardous", "Hazardous", 7, 9, 3),
    ("Pentane", "CCCCC", "alkane", "Hazardous", "Hazardous", 8, 3, 7),
    ("Hexane", "CCCCCC", "alkane", "Hazardous", "Hazardous", 8, 7, 7),
    ("Heptane", "CCCCCCC", "alkane", "Problematic", "Problematic", 6, 2, 7),
    ("Cyclohexane", "C1CCCCC1", "alkane", "Problematic", "Problematic", 6, 3, 7),
    ("Methylcyclohexane", "CC1CCCCC1", "alkane", "Problematic", "Problematic", 6, 2, 7),
    ("Benzene", "c1ccccc1", "arene", "Hazardous", "Highly Hazardous", 6, 10, 3),
    ("Toluene", "Cc1ccccc1", "arene", "Problematic", "Problematic", 5, 6, 3),
    ("Xylenes (p-xylene)", "Cc1ccc(C)cc1", "arene", "Problematic", "Problematic", 4, 2, 5),
    ("D-Limonene", "CC(=C)[C@@H]1CCC(C)=CC1", "terpene", "Problematic", "Problematic", 4, 2, 7),
    ("p-Cymene", "Cc1ccc(C(C)C)cc1", "arene", "Problematic", "Problematic", 4, 5, 5),
    ("Dichloromethane", "ClCCl", "halo-alkane", "Hazardous", "Hazardous", 1, 7, 7),
    ("Chloroform", "ClC(Cl)Cl", "halo-alkane", "Problematic", "Highly Hazardous", 2, 7, 5),
    ("Carbon tetrachloride", "ClC(Cl)(Cl)Cl", "halo-alkane", "Hazardous", "Highly Hazardous", 2, 7, 10),
    ("1,2-Dichloroethane", "ClCCCl", "halo-alkane", "Hazardous", "Highly Hazardous", 4, 10, 3),
    ("Chlorobenzene", "Clc1ccccc1", "halo-arene", "Problematic", "Problematic", 3, 2, 7),
    ("Acetonitrile", "CC#N", "nitrile", "Recommended", "Problematic", 4, 3, 3),
    ("DMF", "CN(C)C=O", "amide", "Hazardous", "Hazardous", 3, 9, 5),
    ("DMAc", "CC(=O)N(C)C", "amide", "Hazardous", "Hazardous", 1, 9, 5),
    ("NMP", "CN1CCCC1=O", "amide", "Hazardous", "Hazardous", 1, 9, 7),
    ("DMPU", "CN1CCCN(C)C1=O", "urea", "Problematic", "Problematic", 1, 6, 7),
    ("DMSO", "CS(C)=O", "sulfoxide", "Recommended", "Problematic", 1, 1, 5),
    ("Sulfolane", "O=S1(=O)CCCC1", "sulfone", "Hazardous", "Hazardous", 1, 9, 7),
    ("Dimethyl carbonate", "COC(=O)OC", "carbonate", "Recommended", "Recommended", 4, 1, 3),
    ("Ethylene carbonate", "O=C1OCCO1", "carbonate", "Problematic", "Problematic", 1, 2, 7),
    ("Propylene carbonate", "CC1COC(=O)O1", "carbonate", "Problematic", "Problematic", 1, 2, 7),
    ("Cyrene", "O=C1CCC2OCC1O2", "ketone", "Problematic", "Problematic", 1, 2, 7),
    ("HMPA", "CN(C)P(=O)(N(C)C)N(C)C", "amide", "Hazardous", "Highly Hazardous", 1, 9, 7),
    ("Nitromethane", "C[N+](=O)[O-]", "nitro", "Hazardous", "Highly Hazardous", 10, 2, 3),
    ("Formic acid", "OC=O", "acid", "Problematic", "Problematic", 3, 7, 3),
    ("Acetic acid", "CC(O)=O", "acid", "Problematic", "Problematic", 3, 7, 3),
    ("Acetic anhydride", "CC(=O)OC(C)=O", "anhydride", "Problematic", "Problematic", 3, 7, 3),
    ("Pyridine", "c1ccncc1", "aza-arene", "Recommended", "Hazardous", 3, 2, 3),
    ("Triethylamine", "CCN(CC)CC", "amine", "Problematic", "Hazardous", 6, 7, 3),
    ("2-Methoxyethanol", "COCCO", "glycol ether", "Hazardous", "Hazardous", 3, 9, 3),
    ("Ethyl L-lactate", "CCOC(=O)[C@@H](C)O", "ester", "Problematic", "Problematic", 3, 4, 5),
    ("Lactic acid", "C[C@H](O)C(O)=O", "acid", "Problematic", "Problematic", 1, 4, 7),
    ("Tetrahydrofurfuryl alcohol", "OCC1CCCO1", "alcohol", "Hazardous", "Hazardous", 1, 9, 5),
    ("Carbon disulfide", "S=C=S", "sulfide", "Hazardous", "Highly Hazardous", 9, 7, 7),
]

# Turpentine is in the CHEM21 guide but is a natural mixture, not a single
# structure, so it has no SMILES and is excluded from a structure-based model.
EXCLUDED_FROM_SOURCE = {
    "Turpentine": "natural mixture, no single molecular structure",
}

CLASS_ORDER = ["Highly Hazardous", "Hazardous", "Problematic", "Recommended"]


def build() -> pd.DataFrame:
    rows, problems = [], []
    for name, smi, family, default_rank, klass, s, h, e in RAW:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            problems.append(f"{name}: unparseable SMILES {smi!r}")
            continue
        if klass not in CLASS_ORDER:
            problems.append(f"{name}: unknown class {klass!r}")
            continue
        rows.append(
            {
                "name": name,
                "smiles": smi,
                "canonical_smiles": Chem.MolToSmiles(mol),
                "formula": rdMolDescriptors.CalcMolFormula(mol),
                "family": family,
                "chem21_default_ranking": default_rank,
                "chem21_class": klass,
                "greenness_rank": CLASS_ORDER.index(klass) + 1,  # 1 worst .. 4 best
                "score_safety": s,
                "score_health": h,
                "score_environment": e,
                "score_worst": max(s, h, e),
                "score_sum": s + h + e,
                "source_doi": SOURCE_DOI,
            }
        )

    if problems:
        raise SystemExit("Dataset build failed:\n  " + "\n  ".join(problems))

    df = pd.DataFrame(rows)

    dupes = df[df.duplicated("canonical_smiles", keep=False)]
    if len(dupes):
        raise SystemExit(f"Duplicate structures:\n{dupes[['name', 'canonical_smiles']]}")

    return df.sort_values(["greenness_rank", "name"]).reset_index(drop=True)


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "data" / "solvents_chem21.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = build()
    df.to_csv(out, index=False)

    print(f"Wrote {out}  ({len(df)} solvents, {df.shape[1]} columns)")
    print("\nClass balance (CHEM21 ranking after discussion):")
    print(df["chem21_class"].value_counts().reindex(CLASS_ORDER).to_string())
    print(f"\nExcluded from the source guide: {EXCLUDED_FROM_SOURCE}")
    print(f"Source: {SOURCE_URL}")


if __name__ == "__main__":
    sys.exit(main())
