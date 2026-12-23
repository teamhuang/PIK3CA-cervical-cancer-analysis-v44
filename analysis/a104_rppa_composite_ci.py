#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analysis 104 (review P0-5): a101 composite — CI, functional-direction annotation,
and post-hoc direction-coded sensitivity.

Adds to a101 WITHOUT touching its pre-registered verdict:
  (1) patient bootstrap 95% CI for the composite raw delta (HS vs WT_strict)
      and for the purity-adjusted HS beta (BCa, B=2000, seed 42).
  (2) per-antibody functional-direction annotation table (which sites are
      conventionally activation-positive vs activation-negative when they rise),
      written as an interpretive annotation, NOT used in the frozen a101 score.
  (3) ONE post-hoc sensitivity (explicitly labelled post-hoc, not confirmatory):
      direction-coded composite = mean of (+1 activation-conventional, -1
      suppression-conventional) z-scores; reported with CI. The pre-registered
      unweighted composite remains the primary composite of record.
Outputs: a104_composite_ci.tsv, a104_direction_annotation.tsv, a104_summary.json
Deterministic (seed 42).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["NUMEXPR_NUM_THREADS"] = "1"
import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
SEED = 42

rppa = pd.read_csv(os.path.join(OUT, "a24_rppa_case_matrix.tsv"), sep="\t", index_col=0)
rppa = rppa[rppa.index.notna()]; rppa.index = rppa.index.astype(str)
meta = pd.read_csv(os.path.join(OUT, "a21_n1_state_scores.tsv"), sep="\t")

IMMUNE = ["PTPRC","CD2","CD3D","CD3E","CD8A","CD4","LCK","CSF1R","CD68","ITGAM",
          "LCP1","IKZF1","CCL19","CD79A","HLA-A","HLA-B","HLA-C","B2M","GZMA","PRF1","TAP1"]
STROMAL = ["COL1A1","COL1A2","COL3A1","ACTA2","TAGLN","THY1","VIM","FAP","LUM","DCN",
           "POSTN","SPARC","FN1","MMP2"]
EPI = ["EPCAM","CDH1","KRT5","KRT14","KRT6A","TP63","KRT7","KRT19"]
cnt = pd.read_csv(os.path.join(OUT, "tcga_cesc_rna_counts.tsv"), sep="\t", index_col=0)
gidx = {g: i for i, g in enumerate(cnt.index)}
cpm = cnt / cnt.sum(axis=0).values * 1e6
L = np.log2(cpm.values + 1.0); L = np.nan_to_num(L)
samples = list(cnt.columns)
def sig_score(names, keep):
    idx = [gidx[g] for g in names if g in gidx]
    sub = L[np.ix_(idx, [samples.index(s) for s in keep])]
    Z = (sub - sub.mean(axis=1, keepdims=True)) / (sub.std(axis=1, ddof=1, keepdims=True) + 1e-9)
    return Z.mean(axis=0)

FAM = ["AKT_pS473","AKT_pT308","MTOR_pS2448","P70S6K_pT389","S6_pS235S236","S6_pS240S244",
       "4EBP1_pS65","4EBP1_pT37T46","4EBP1_pT70","PRAS40_pT246","NDRG1_pT346",
       "GSK3ALPHABETA_pS21S9","GSK3_pS9","PDK1_pS241","RICTOR_pT1135","TUBERIN_pT1462",
       "AMPKALPHA_pT172"]
PHOSPHO = [a for a in FAM if "_p" in a]

patients = [p for p in rppa.columns if p in set(meta.patient)]
d = meta.set_index("patient").loc[patients].copy()
keep = list(d["sample"])
d["ImmuneScore"] = sig_score(IMMUNE, keep)
d["StromalScore"] = sig_score(STROMAL, keep)
d["EpiScore"] = sig_score(EPI, keep)
dc = d[d["group"].isin(["HS", "WT_strict"])].reset_index()
dc["HS"] = (dc["group"] == "HS").astype(int)

comp = rppa.loc[PHOSPHO].T.groupby(level=0).mean()
z = (comp - comp.mean()) / (comp.std(ddof=1) + 1e-9)
dc["comp_unweighted"] = dc.patient.map(z.mean(axis=1))
# post-hoc direction-coded composite (interpretive sensitivity only):
# activation-conventional = +1: pAKT(S473/T308), pmTOR(S2448), p70S6K(T389), S6(both),
#   4EBP1(all three; phosphorylation releases eIF4E repression), PRAS40(T246; relieves
#   inhibitory binding to raptor), NDRG1(T346; standard SGK1/mTORC2 output readout).
# suppression-conventional = -1: GSK3 pS9 (phosphorylation INHIBITS GSK3), AMPK pT172
#   (AMPK activation inhibits mTORC1), TUBERIN pT1462 (TSC2 phosphorylation by AKT
#   relieves mTORC1 inhibition -> conventionally read as activation-positive; BUT the
#   reviewer reads it as TSC2 inhibition of mTORC1 decreasing: ambiguous, we code +1
#   per the dominant cancer-literature convention and note the ambiguity), PDK1 pS241
#   (+1; PDK1 autophosphorylation ~ activity), RICTOR pT1135 (ambiguous; mTORC2 marker
#   conventionally +1).
# Ambiguity is exactly why the unweighted composite stays primary.
DIR = {a: +1 for a in PHOSPHO}
for a in ["GSK3ALPHABETA_pS21S9", "GSK3_pS9", "AMPKALPHA_pT172"]:
    DIR[a] = -1
dc["comp_direction_coded"] = dc.patient.map(
    pd.Series({p: np.mean([DIR[a] * z.loc[p, a] for a in PHOSPHO]) for p in z.index}))

cov = "C(histology) + C(stage) + C(hpv) + age_z"
adj = cov + " + ImmuneScore + StromalScore + EpiScore"

def boot_ci(col, B=2000):
    rng = np.random.default_rng(SEED)
    sub = dc.dropna(subset=[col]).reset_index(drop=True)
    hs = sub.HS.values.astype(bool); x = sub[col].values
    obs = x[hs].mean() - x[~hs].mean()
    n = len(sub); deltas = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        s = sub.iloc[idx]
        if s.HS.nunique() < 2: deltas[b] = np.nan; continue
        deltas[b] = s.loc[s.HS == 1, col].mean() - s.loc[s.HS == 0, col].mean()
    deltas = deltas[~np.isnan(deltas)]
    # BCa acceleration via jackknife
    jack = np.empty(n)
    for i in range(n):
        s2 = sub.drop(sub.index[i])
        jack[i] = s2.loc[s2.HS == 1, col].mean() - s2.loc[s2.HS == 0, col].mean()
    theta = jack.mean(); se_j = jack.std(ddof=1)
    z0 = np.mean(deltas < obs)
    accel = np.sum((theta - jack) ** 3) / (6 * (np.sum((theta - jack) ** 2) ** 1.5) + 1e-12)
    from scipy import stats as st
    a1 = st.norm.ppf(0.025); a2 = st.norm.ppf(0.975)
    a1c = st.norm.cdf(z0 + z0 / (1 - accel * z0) * 0 + (z0 + a1) / (1 - accel * (z0 + a1)))
    a2c = st.norm.cdf((z0 + a2) / (1 - accel * (z0 + a2)))
    lo, hi = np.percentile(deltas, [100 * a1c, 100 * a2c])
    plo, phi = np.percentile(deltas, [2.5, 97.5])
    return dict(obs=float(obs), bca_lo=float(lo), bca_hi=float(hi),
                pct_lo=float(plo), pct_hi=float(phi), n_boot=int(len(deltas)), B=B)

# adjusted-beta bootstrap (refit purity-adjusted OLS per resample)
def boot_beta_adj(col, B=2000):
    rng = np.random.default_rng(SEED + 1)
    sub = dc.dropna(subset=[col, "HS"]).reset_index(drop=True)
    n = len(sub); betas = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        s = sub.iloc[idx]
        if s.HS.nunique() < 2: betas[b] = np.nan; continue
        try:
            m = smf.ols(f"{col} ~ HS + {adj}", data=s.rename(columns={col: col})).fit()
            betas[b] = m.params["HS"]
        except Exception:
            betas[b] = np.nan
    betas = betas[~np.isnan(betas)]
    obs = smf.ols(f"{col} ~ HS + {adj}", data=sub).fit().params["HS"]
    from scipy import stats as st
    z0 = np.mean(betas < obs)
    jack = np.empty(n)
    for i in range(n):
        s2 = sub.drop(sub.index[i])
        try:
            jack[i] = smf.ols(f"{col} ~ HS + {adj}", data=s2).fit().params["HS"]
        except Exception:
            jack[i] = np.nan
    jack = jack[~np.isnan(jack)]
    theta = jack.mean()
    accel = np.sum((theta - jack) ** 3) / (6 * (np.sum((theta - jack) ** 2) ** 1.5) + 1e-12)
    from scipy import stats as st
    a1 = st.norm.ppf(0.025); a2 = st.norm.ppf(0.975)
    a1c = st.norm.cdf((z0 + a1) / (1 - accel * (z0 + a1)))
    a2c = st.norm.cdf((z0 + a2) / (1 - accel * (z0 + a2)))
    lo, hi = np.percentile(betas, [100 * a1c, 100 * a2c])
    plo, phi = np.percentile(betas, [2.5, 97.5])
    return dict(obs_beta=float(obs), bca_lo=float(lo), bca_hi=float(hi),
                pct_lo=float(plo), pct_hi=float(phi), n_boot=int(len(betas)))

res = {
    "unweighted_composite": dict(
        delta=boot_ci("comp_unweighted"), beta_adj=boot_beta_adj("comp_unweighted")),
    "direction_coded_posthoc": dict(
        delta=boot_ci("comp_direction_coded"), beta_adj=boot_beta_adj("comp_direction_coded")),
}

pd.DataFrame([
    dict(composite=k, quantity=q, **{kk: vv for kk, vv in v.items()})
    for k, d_ in res.items() for q, v in d_.items()
]).to_csv(os.path.join(OUT, "a104_composite_ci.tsv"), sep="\t", index=False)

# direction annotation table (interpretive)
NOTE = {
 "AKT_pS473": ("activation-positive", "mTORC2/PDK2 site; canonical AKT activation"),
 "AKT_pT308": ("activation-positive", "PDK1 site; canonical AKT activation"),
 "MTOR_pS2448": ("activation-positive", "mTORC1 activity-associated autophosphorylation-site readout"),
 "P70S6K_pT389": ("activation-positive", "mTORC1 direct substrate; canonical mTORC1 output"),
 "S6_pS235S236": ("activation-positive", "p70S6K substrate; mTORC1 output"),
 "S6_pS240S244": ("activation-positive", "p70S6K substrate; mTORC1 output"),
 "4EBP1_pS65": ("activation-positive", "mTORC1 substrate; releases eIF4E repression"),
 "4EBP1_pT37T46": ("activation-positive", "priming phosphorylation for subsequent S65"),
 "4EBP1_pT70": ("activation-positive", "mTORC1-associated site"),
 "PRAS40_pT246": ("activation-positive", "AKT site; relieves raptor inhibition of mTORC1"),
 "NDRG1_pT346": ("activation-positive", "SGK1/mTORC2-output readout"),
 "GSK3ALPHABETA_pS21S9": ("activation-negative", "phosphorylation INHIBITS GSK3 (AKT output)"),
 "GSK3_pS9": ("activation-negative", "phosphorylation INHIBITS GSK3beta (AKT output)"),
 "PDK1_pS241": ("activation-positive", "PDK1 activation-loop autophosphorylation"),
 "RICTOR_pT1135": ("ambiguous", "mTORC2-associated; not a clean activity readout"),
 "TUBERIN_pT1462": ("ambiguous", "AKT-phosphorylated TSC2 site; conventionally read as mTORC1-permissive, but site-specific causality is not absolute"),
 "AMPKALPHA_pT172": ("activation-negative", "AMPK activation; AMPK inhibits mTORC1"),
}
pd.DataFrame([dict(antibody=a, in_composite=(a in PHOSPHO), direction=NOTE[a][0],
                  note=NOTE[a][1]) for a in FAM]).to_csv(
    os.path.join(OUT, "a104_direction_annotation.tsv"), sep="\t", index=False)

with open(os.path.join(OUT, "a104_summary.json"), "w") as f:
    json.dump(dict(analysis="a104", seed=SEED, B=2000,
                   primary_composite="unweighted (a101, unchanged)",
                   posthoc_sensitivity="direction-coded; interpretive only",
                   results=res), f, indent=2)
print(json.dumps(res, indent=2))
