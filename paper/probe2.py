import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT/"src"))
from descriptors import FEATURE_NAMES, featurize_frame, morgan_fingerprint, to_mol
from rdkit import DataStructs
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform, pdist

df = featurize_frame(pd.read_csv(ROOT/"data"/"solvents_chem21.csv"))
X = df[FEATURE_NAMES].values
out = {"binary_red_band": {}, "rogi": {}}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
NPERM, NTREE = 150, 400
def rf(): return Pipeline([("s",StandardScaler()),
    ("m",RandomForestClassifier(n_estimators=NTREE,class_weight="balanced_subsample",random_state=42,n_jobs=-1))])

for axis in ["score_safety","score_health","score_environment"]:
    yb = (df[axis].values >= 7).astype(int)
    p = cross_val_predict(rf(), X, yb, cv=cv, method="predict_proba", n_jobs=-1)[:,1]
    auc = roc_auc_score(yb, p); null=[]
    for k in range(NPERM):
        ys = np.random.default_rng(k).permutation(yb)
        ps = cross_val_predict(rf(), X, ys, cv=cv, method="predict_proba", n_jobs=-1)[:,1]
        null.append(roc_auc_score(ys, ps))
    null=np.array(null)
    out["binary_red_band"][axis] = {"n_positive": int(yb.sum()), "auc": round(float(auc),3),
        "null_mean": round(float(null.mean()),3), "null_sd": round(float(null.std()),3),
        "n_permutations": NPERM, "n_trees": NTREE,
        "p_value": round(float(((null>=auc).sum()+1)/(len(null)+1)),4)}
    print(axis, out["binary_red_band"][axis], flush=True)

# ---- ROGI (Aldeghi et al.) on two representations ---------------------------
def rogi(D, y):
    y = np.asarray(y, float)
    y = (y - y.min())/(y.max()-y.min())
    D = D/D.max()
    Z = linkage(squareform(D, checks=False), method="complete")
    s0 = y.std()
    ts = np.linspace(0, 1, 101)
    sig = []
    for t in ts:
        lab = fcluster(Z, t=t, criterion="distance")
        means = pd.Series(y).groupby(lab).transform("mean").values
        sig.append(means.std())
    return float(np.trapezoid(2*(s0-np.array(sig)), ts)), float(s0)

fps=[morgan_fingerprint(to_mol(s)) for s in df.smiles]
n=len(fps); Dt=np.zeros((n,n))
for i in range(n):
    sims=DataStructs.BulkTanimotoSimilarity(fps[i],fps)
    Dt[i]=1-np.array(sims)
np.fill_diagonal(Dt,0); Dt=(Dt+Dt.T)/2
Xs=StandardScaler().fit_transform(X); De=squareform(pdist(Xs,"euclidean"))
for axis in ["score_safety","score_health","score_environment","score_worst"]:
    r_t,_=rogi(Dt, df[axis].values); r_e,_=rogi(De, df[axis].values)
    out["rogi"][axis]={"ecfp4_tanimoto": round(r_t,3), "descriptor_euclidean": round(r_e,3)}
print(json.dumps(out["rogi"], indent=1))
(ROOT/"paper"/"results"/"probe2.json").write_text(json.dumps(out, indent=2))
