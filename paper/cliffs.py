import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT/"src"))
from descriptors import morgan_fingerprint, to_mol
from rdkit import DataStructs
FIG = ROOT/"paper"/"figures"; FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT/"data"/"solvents_chem21.csv")
fps = [morgan_fingerprint(to_mol(s)) for s in df.smiles]
n = len(df); rows = []
for i in range(n):
    sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i+1:])
    for k, s in enumerate(sims):
        j = i+1+k
        rows.append((df.name[i], df.name[j], s,
                     abs(df.score_safety[i]-df.score_safety[j]),
                     abs(df.score_health[i]-df.score_health[j]),
                     abs(df.score_environment[i]-df.score_environment[j])))
p = pd.DataFrame(rows, columns=["a","b","tanimoto","d_safety","d_health","d_env"])
out = {"n_pairs": len(p)}
for thr in [0.4, 0.5, 0.6]:
    hi = p[p.tanimoto >= thr]
    out[f"pairs_tanimoto_ge_{thr}"] = {
        "n": int(len(hi)),
        "mean_d_safety": round(float(hi.d_safety.mean()), 2),
        "mean_d_health": round(float(hi.d_health.mean()), 2),
        "mean_d_env": round(float(hi.d_env.mean()), 2),
        "frac_d_health_ge_4": round(float((hi.d_health >= 4).mean()), 3)}
out["all_pairs"] = {"mean_d_safety": round(float(p.d_safety.mean()),2),
                    "mean_d_health": round(float(p.d_health.mean()),2),
                    "mean_d_env": round(float(p.d_env.mean()),2),
                    "frac_d_health_ge_4": round(float((p.d_health>=4).mean()),3)}
# Spearman of similarity vs label difference
from scipy.stats import spearmanr
for c in ["d_safety","d_health","d_env"]:
    r, pv = spearmanr(p.tanimoto, p[c])
    out[f"spearman_{c}"] = {"rho": round(float(r),3), "p": float(pv)}
# worst cliffs
cl = p[p.tanimoto >= 0.5].sort_values("d_health", ascending=False).head(8)
out["health_cliffs"] = cl.round(3).to_dict("records")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
r2 = {"Safety": 0.399, "Environment": 0.223, "Worst-of-three": 0.127, "Health": -0.061}
cols = ["#4d9221" if v > 0.3 else "#f7d08a" if v > 0.15 else "#ef8a62" if v > 0 else "#b2182b" for v in r2.values()]
axes[0].bar(list(r2), list(r2.values()), color=cols)
axes[0].axhline(0, color="black", lw=.8)
axes[0].set_ylabel("Out-of-fold $R^2$"); axes[0].set_ylim(-0.2, 0.5)
for i, (k, v) in enumerate(r2.items()):
    axes[0].text(i, v + (0.02 if v > 0 else -0.05), f"{v:+.2f}", ha="center", fontsize=9)
axes[0].set_title("(a) Predictability by CHEM21 hazard axis"); axes[0].grid(alpha=.25, axis="y")
axes[0].tick_params(axis="x", labelrotation=12)

axes[1].scatter(p.tanimoto, p.d_health, s=6, alpha=.18, color="#b2182b", label="|Δ health|")
axes[1].scatter(p.tanimoto, p.d_safety, s=6, alpha=.18, color="#4d9221", label="|Δ safety|")
axes[1].set_xlabel("Tanimoto similarity (ECFP4) between solvent pair")
axes[1].set_ylabel("Absolute sub-score difference")
axes[1].set_title("(b) Label discontinuity in structural space")
leg = axes[1].legend(fontsize=8, frameon=False, markerscale=2.5)
for lh in leg.legend_handles: lh.set_alpha(1)
axes[1].grid(alpha=.25)
fig.savefig(FIG/"fig11_axis_and_cliffs.png", dpi=130, bbox_inches="tight"); plt.close(fig)

(ROOT/"paper"/"results"/"cliffs.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
