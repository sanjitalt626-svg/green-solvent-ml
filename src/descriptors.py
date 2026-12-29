"""
descriptors.py
==============
Molecular descriptor calculation. Shared by the research pipeline and the
Streamlit app so that a solvent is featurised identically in both.

All descriptors are COMPUTED from the molecular structure by RDKit. Nothing
here is looked up or tabulated, so every feature is reproducible from the
SMILES string alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

# Interpretable, chemical-engineering-relevant descriptor set.
# Each entry: output column name -> callable(mol) -> float
DESCRIPTORS: dict[str, callable] = {
    # --- size / bulk -------------------------------------------------------
    "MolWt": Descriptors.MolWt,
    "HeavyAtomCount": lambda m: float(m.GetNumHeavyAtoms()),
    "LabuteASA": Descriptors.LabuteASA,
    "MolMR": Crippen.MolMR,                      # molar refractivity ~ polarisability
    # --- lipophilicity / partitioning -------------------------------------
    "MolLogP": Crippen.MolLogP,                  # octanol-water logP (Crippen)
    # --- polarity / H-bonding ---------------------------------------------
    "TPSA": Descriptors.TPSA,
    "NumHDonors": lambda m: float(rdMolDescriptors.CalcNumHBD(m)),
    "NumHAcceptors": lambda m: float(rdMolDescriptors.CalcNumHBA(m)),
    # --- flexibility / shape ----------------------------------------------
    "NumRotatableBonds": lambda m: float(rdMolDescriptors.CalcNumRotatableBonds(m)),
    "FractionCSP3": lambda m: float(rdMolDescriptors.CalcFractionCSP3(m)),
    "RingCount": lambda m: float(rdMolDescriptors.CalcNumRings(m)),
    "NumAromaticRings": lambda m: float(rdMolDescriptors.CalcNumAromaticRings(m)),
    # --- topology / complexity --------------------------------------------
    "BertzCT": Descriptors.BertzCT,
    "HallKierAlpha": Descriptors.HallKierAlpha,
    "Kappa2": Descriptors.Kappa2,
    "Chi1v": Descriptors.Chi1v,
    # --- heteroatom composition (drives much of the H and E scoring) -------
    "NumHeteroatoms": lambda m: float(rdMolDescriptors.CalcNumHeteroatoms(m)),
    "NumHalogens": lambda m: float(
        sum(a.GetSymbol() in ("F", "Cl", "Br", "I") for a in m.GetAtoms())
    ),
    "NumN": lambda m: float(sum(a.GetSymbol() == "N" for a in m.GetAtoms())),
    "NumO": lambda m: float(sum(a.GetSymbol() == "O" for a in m.GetAtoms())),
    "NumS": lambda m: float(sum(a.GetSymbol() == "S" for a in m.GetAtoms())),
    # --- functional-group flags (cheap, interpretable) ---------------------
    "NumCarbonyl": lambda m: float(
        len(m.GetSubstructMatches(Chem.MolFromSmarts("[CX3]=[OX1]")))
    ),
    "NumEtherO": lambda m: float(
        len(m.GetSubstructMatches(Chem.MolFromSmarts("[OD2]([#6])[#6]")))
    ),
    "NumAlcoholOH": lambda m: float(
        len(m.GetSubstructMatches(Chem.MolFromSmarts("[OX2H][CX4]")))
    ),
    "NumNitro": lambda m: float(
        len(m.GetSubstructMatches(Chem.MolFromSmarts("[N+](=O)[O-]")))
    ),
    "NumAmide": lambda m: float(
        len(m.GetSubstructMatches(Chem.MolFromSmarts("C(=O)N")))
    ),
}

DESCRIPTOR_NAMES: list[str] = list(DESCRIPTORS)

# Derived ratio features: cheap, and they normalise away raw size.
DERIVED_NAMES = ["TPSA_per_MolWt", "HeteroFraction"]

FEATURE_NAMES: list[str] = DESCRIPTOR_NAMES + DERIVED_NAMES

_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def to_mol(smiles: str) -> Chem.Mol | None:
    """Parse a SMILES string, returning None if it is not valid."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip())


def describe_mol(mol: Chem.Mol) -> dict[str, float]:
    """Compute the full descriptor vector for one RDKit molecule."""
    out: dict[str, float] = {}
    for name, fn in DESCRIPTORS.items():
        try:
            out[name] = float(fn(mol))
        except Exception:
            out[name] = np.nan

    mw = out.get("MolWt") or np.nan
    heavy = out.get("HeavyAtomCount") or np.nan
    out["TPSA_per_MolWt"] = out["TPSA"] / mw if mw else np.nan
    out["HeteroFraction"] = out["NumHeteroatoms"] / heavy if heavy else np.nan
    return out


def describe_smiles(smiles: str) -> dict[str, float] | None:
    """Descriptor vector straight from a SMILES string; None if unparseable."""
    mol = to_mol(smiles)
    return None if mol is None else describe_mol(mol)


def featurize_frame(df: pd.DataFrame, smiles_col: str = "smiles") -> pd.DataFrame:
    """
    Add a descriptor column per feature to a dataframe of molecules.

    Rows whose SMILES cannot be parsed are dropped and reported in the
    returned frame's ``.attrs['dropped']``.
    """
    records, keep, dropped = [], [], []
    for idx, smi in df[smiles_col].items():
        feats = describe_smiles(smi)
        if feats is None:
            dropped.append((idx, smi))
            continue
        records.append(feats)
        keep.append(idx)

    feat_df = pd.DataFrame(records, index=keep)[FEATURE_NAMES]
    out = pd.concat([df.loc[keep], feat_df], axis=1)
    out.attrs["dropped"] = dropped
    return out


def morgan_fingerprint(mol: Chem.Mol):
    """Morgan (ECFP4) fingerprint, used for the applicability-domain check."""
    return _FP_GEN.GetFingerprint(mol)
