#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P0-1 + P0-3 (Cancer Medicine strengthening), bulk TCGA-CESC.

Reuses the EXACT frozen pipeline:
  - signature: analysis/TCGA-HS-state_v1.1_HS14.tsv (14 genes)
  - covariates + per-gene scores + HS/KD/OTHER/WT groups: analysis/a25_hs14_state_scores.tsv
  - primary model formula identical to a25 M0:
        state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z
  - estimator: statsmodels OLS (classical cov), same as a25 (NOT HC1) -> keeps
    every new table consistent with the authoritative a25/a27 numbers.

Outputs (all under analysis/):
  a60_honedropped_forest.tsv      leave-one-drop gene sensitivity (beta, se, ci, p)
  a60_allele_contrasts.tsv        HS vs KINASE vs OTHER-PIK3CA vs strict WT (beta, ci)
  a60_nestedcv.tsv                nested-CV discrimination per fold/N and baseline contrast
  a60_nestedcv_summary.tsv        mean AUC / d (honest vs leaky vs random)
  a60_purity_adjust.tsv           purity + epithelial-differentiation confounder correction
  a60_summary.json                machine-readable headline numbers

Seeds fixed; BLAS/OMP threads pinned to 1 BEFORE numpy import (execution hygiene).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
SEED = 42
BASE14 = "state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z"

meta = pd.read_csv(os.path.join(OUT, "a25_hs14_state_scores.tsv"), sep="\t")
sig = pd.read_csv(os.path.join(OUT, "TCGA-HS-state_v1.1_HS14.tsv"), sep="\t")
GC = "gene" if "gene" in sig.columns else sig.columns[0]
SIG14 = sig[GC].astype(str).tolist()
meta["HS"] = (meta["group"] == "HS").astype(int)

# ---------------------------------------------------------------- helpers
def ci_from(model, term):
    b = float(model.params[term]); se = float(model.bse[term])
    lo, hi = b - 1.959963985 * se, b + 1.959963985 * se
    return b, se, lo, hi, float(model.pvalues[term])

# ---------------------------------------------------------------- P0-1B gene-drop
gcols = [f"g_{g}" for g in SIG14]
missing = [g for g in SIG14 if f"g_{g}" not in meta.columns]
rows = []
# full signature reference
mfull = smf.ols(BASE14, data=meta.dropna(subset=gcols + ["HS"])).fit()
rows.append(dict(model="full14", dropped="", **dict(zip(
    ["beta", "se", "ci_lo", "ci_hi", "p", "n"], ci_from(mfull, "HS") + (int(mfull.nobs),)))))
for g in SIG14:
    keep = [c for c in gcols if c != f"g_{g}"]
    df = meta.dropna(subset=keep + ["HS"]).copy()
    df["state14"] = df[keep].mean(axis=1)
    mm = smf.ols(BASE14, data=df).fit()
    b, se, lo, hi, p = ci_from(mm, "HS")
    rows.append(dict(model="drop1", dropped=g, beta=b, se=se, ci_lo=lo, ci_hi=hi,
                     p=p, n=int(mm.nobs)))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "a60_genedropped_forest.tsv"), sep="\t", index=False)

# ---------------------------------------------------------------- P0-1C allele contrasts
sub = meta[meta["group"].isin(["HS", "KD", "OTHER", "WT_strict"])].copy()
sub["group"] = pd.Categorical(sub["group"], categories=["WT_strict", "HS", "KD", "OTHER"])
form = "state14 ~ C(group) + C(histology) + C(stage) + C(hpv) + age_z"
mac = smf.ols(form, data=sub).fit()
al = []
for lab, term in [("HS_helical", "C(group)[T.HS]"),
                  ("KINASE_H1047R", "C(group)[T.KD]"),
                  ("OTHER_PIK3CA", "C(group)[T.OTHER]")]:
    b, se, lo, hi, p = ci_from(mac, term)
    al.append(dict(contrast=f"{lab}_vs_WT_strict", beta=b, se=se, ci_lo=lo, ci_hi=hi, p=p, n=int(mac.nobs)))
# per-allele vs strict WT
sub2 = meta[meta["group"].isin(["HS", "WT_strict"])].copy()
sub2["E542K"] = (sub2["allele"] == "E542K").astype(int)
sub2["E545K"] = (sub2["allele"] == "E545K").astype(int)
ma2 = smf.ols("state14 ~ E542K + E545K + C(histology) + C(stage) + C(hpv) + age_z", data=sub2).fit()
for lab, term in [("E542K", "E542K"), ("E545K", "E545K")]:
    b, se, lo, hi, p = ci_from(ma2, term)
    al.append(dict(contrast=f"{lab}_vs_WT_strict", beta=b, se=se, ci_lo=lo, ci_hi=hi, p=p, n=int(ma2.nobs)))
pd.DataFrame(al).to_csv(os.path.join(OUT, "a60_allele_contrasts.tsv"), sep="\t", index=False)

# ---------------------------------------------------------------- P0-1A nested CV (no leakage)
# load raw counts -> log2CPM
cnt = pd.read_csv(os.path.join(OUT, "tcga_cesc_rna_counts.tsv"), sep="\t", index_col=0)
cnt = cnt.select_dtypes(include=[np.number])          # gene_name index stays as str
cnt = cnt.astype("float32")
cnt = cnt.groupby(level=0).max()                     # dedupe gene rows
cnt = cnt[meta["sample"].astype(str).tolist()]        # align to meta order (304)
cpm = cnt / cnt.sum(axis=0).values * 1e6
L = np.log2(cpm.values + 1.0)                         # genes x samples
L = np.nan_to_num(L, nan=0.0, posinf=0.0, neginf=0.0)
genes = cnt.index.astype(str).tolist()
gidx = {g: i for i, g in enumerate(genes)}
sig_idx = [gidx[g] for g in SIG14 if g in gidx]
assert len(sig_idx) == 14 - len(missing), (len(sig_idx), missing)

HSv = meta["HS"].values.astype(int)
WTv = (meta["group"].values == "WT_strict")
# nuisance design for residualization (no HS): histology, stage, hpv, age
nuis = pd.get_dummies(meta[["histology", "stage", "hpv"]], drop_first=True).astype(float)
nuis["age_z"] = meta["age_z"].astype(float)
Nuis = np.column_stack([np.ones(len(meta)), nuis.values])  # samples x p

def topN_genes_by_hs(train_mask):
    """Residualize all genes on nuisance covars using TRAIN rows, then rank by |t| of HS vs non-HS on residuals."""
    Yt = L[:, train_mask]                              # genes x ntrain
    Xt = Nuis[train_mask]
    beta, *_ = np.linalg.lstsq(Xt, Yt.T, rcond=None)  # p x ntrain
    resid = Yt.T - Xt @ beta                          # ntrain x genes
    hs_tr = HSv[train_mask]
    n1, n0 = int((hs_tr == 1).sum()), int((hs_tr == 0).sum())
    m1 = resid[hs_tr == 1].mean(axis=0)
    m0 = resid[hs_tr == 0].mean(axis=0)
    sp = resid.std(axis=0, ddof=1) + 1e-9
    tstat = (m1 - m0) / (sp * np.sqrt(1 / max(n1, 1) + 1 / max(n0, 1)) + 1e-9)
    order = np.argsort(-np.abs(tstat))
    return order, resid

def score_composite(train_mask, test_mask, gene_ids):
    """Standardize each gene on TRAIN, score composite (mean z) on TRAIN+TEST."""
    mu = L[gene_ids][:, train_mask].mean(axis=1, keepdims=True)
    sd = L[gene_ids][:, train_mask].std(axis=1, ddof=1, keepdims=True) + 1e-9
    z = (L[gene_ids] - mu) / sd                        # genes x all samples
    comp = z.mean(axis=0)                              # all samples
    ytr, yte = comp[train_mask], comp[test_mask]
    hstr, hste = HSv[train_mask], HSv[test_mask]
    # held-out AUC for HS vs non-HS within WT_strict-or-HS context (drop OTHER/KD/AMP in eval)
    keep_te = np.isin(meta["group"].values[test_mask], ["HS", "WT_strict"])
    if keep_te.sum() > 4 and hste[keep_te].std() > 0:
        auc = roc_auc_score(hste[keep_te], yte[keep_te])
    else:
        auc = np.nan
    # held-out Cohen's d (HS vs WT)
    a = yte[keep_te][hste[keep_te] == 1]; b = yte[keep_te][hste[keep_te] == 0]
    d = (a.mean() - b.mean()) / (np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) + 1e-9)
    return auc, d, comp

rng = np.random.default_rng(SEED)
from sklearn.model_selection import RepeatedStratifiedKFold
N_SETS = [5, 10, 14, 20, 50]
K, RREP = 5, 10
rskf = RepeatedStratifiedKFold(n_splits=K, n_repeats=RREP, random_state=SEED)
cvrows = []
leaky, rnd = [], []
# leaky baseline: frozen g_* global-z composite (full-cohort standardization)
frozen_comp = meta[gcols].mean(axis=1).values
# random-gene null: composite of 14 random genes (global z), averaged over draws
rnd_aucs = []
for _rep in range(20):
    rg = rng.choice(len(genes), size=14, replace=False)
    rc = ((L[rg] - L[rg].mean(axis=1, keepdims=True)) /
          (L[rg].std(axis=1, ddof=1, keepdims=True) + 1e-9)).mean(axis=0)
    keep = np.isin(meta["group"].values, ["HS", "WT_strict"])
    rnd_aucs.append(roc_auc_score(HSv[keep], rc[keep]))
leak_keep = np.isin(meta["group"].values, ["HS", "WT_strict"])
leaky_auc = roc_auc_score(HSv[leak_keep], frozen_comp[leak_keep])

foldid = 0
for train_mask, test_mask in rskf.split(np.zeros(len(meta)), HSv):
    foldid += 1
    order, _ = topN_genes_by_hs(train_mask)
    for N in N_SETS:
        gene_ids = order[:N]
        auc, d, _ = score_composite(train_mask, test_mask, gene_ids)
        cvrows.append(dict(fold=foldid, N=N, auc=auc, d=d))
        # leaky per-fold: frozen composite scored with full-cohort standardization (test rows)
        keep_te = np.isin(meta["group"].values[test_mask], ["HS", "WT_strict"])
        if keep_te.sum() > 4 and HSv[test_mask][keep_te].std() > 0:
            leaky.append(roc_auc_score(HSv[test_mask][keep_te], frozen_comp[test_mask][keep_te]))
cv = pd.DataFrame(cvrows)
cv.to_csv(os.path.join(OUT, "a60_nestedcv.tsv"), sep="\t", index=False)
summ = []
for N in N_SETS:
    s = cv[cv.N == N]["auc"].dropna().values
    dd = cv[cv.N == N]["d"].dropna().values
    summ.append(dict(kind="nested_honest", N=N, mean_auc=s.mean(),
                     lo=np.percentile(s, 2.5), hi=np.percentile(s, 97.5),
                     mean_d=np.mean(dd)))
summ.append(dict(kind="frozen_leaky_baseline", N=14, mean_auc=np.mean(leaky),
                 lo=np.percentile(leaky, 2.5), hi=np.percentile(leaky, 97.5),
                 mean_d=np.nan))
summ.append(dict(kind="random_gene_null", N=14, mean_auc=np.mean(rnd_aucs),
                 lo=np.percentile(rnd_aucs, 2.5), hi=np.percentile(rnd_aucs, 97.5),
                 mean_d=np.nan))
sm = pd.DataFrame(summ)
sm.to_csv(os.path.join(OUT, "a60_nestedcv_summary.tsv"), sep="\t", index=False)

# ---------------------------------------------------------------- P0-3 purity / differentiation correction
IMMUNE = ["PTPRC","CD2","CD3D","CD3E","CD8A","CD4","LCK","CSF1R","CD68","ITGAM",
          "LCP1","IKZF1","CCL19","CD79A","HLA-A","HLA-B","HLA-C","B2M","GZMA","PRF1","TAP1"]
STROMAL = ["COL1A1","COL1A2","COL3A1","ACTA2","TAGLN","THY1","VIM","FAP","LUM","DCN",
           "POSTN","SPARC","FN1","MMP2"]
EPI = ["EPCAM","CDH1","KRT5","KRT14","KRT6A","TP63","KRT7","KRT19"]

def sig_score(names):
    idx = [gidx[g] for g in names if g in gidx]
    Zs = (L[idx] - L[idx].mean(axis=1, keepdims=True)) / (L[idx].std(axis=1, ddof=1, keepdims=True) + 1e-9)
    return Zs.mean(axis=0), len(idx)

immune_sc, ni = sig_score(IMMUNE)
stromal_sc, ns = sig_score(STROMAL)
epi_sc, ne = sig_score(EPI)
d3 = meta.copy()
d3["ImmuneScore"] = immune_sc; d3["StromalScore"] = stromal_sc; d3["EpiScore"] = epi_sc
d3["Estimate"] = immune_sc + stromal_sc
d3["PurityProxy"] = -d3["Estimate"]
form3 = ("state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z "
         "+ ImmuneScore + StromalScore + EpiScore")
m_b = smf.ols(BASE14, data=d3).fit()
m_a = smf.ols(form3, data=d3).fit()
bb, sb, blo, bhi, bp = ci_from(m_b, "HS")
ba, sa, lalo, lahi, pap = ci_from(m_a, "HS")
prows = [dict(model="base_HS_only", term="HS", beta=bb, se=sb, ci_lo=blo, ci_hi=bhi, p=bp, n=int(m_b.nobs))]
for t in ["ImmuneScore", "StromalScore", "EpiScore"]:
    x = ci_from(m_a, t); prows.append(dict(model="adjusted", term=t, beta=x[0], se=x[1],
                ci_lo=x[2], ci_hi=x[3], p=x[4], n=int(m_a.nobs)))
prows.append(dict(model="adjusted_HS", term="HS", beta=ba, se=sa, ci_lo=lalo, ci_hi=lahi, p=pap, n=int(m_a.nobs)))
pd.DataFrame(prows).to_csv(os.path.join(OUT, "a60_purity_adjust.tsv"), sep="\t", index=False)

d1 = [r['beta'] for r in rows if r['model'] == 'drop1']
summary = {
 "signature_genes_used": 14 - len(missing), "signature_missing_in_counts": missing,
 "genedrop_beta_range": [float(min(d1)), float(max(d1))],
 "allele": {r['contrast']: {"beta": r['beta'], "ci": [r['ci_lo'], r['ci_hi']], "p": r['p']} for r in al},
 "nestedcv_N14": {"mean_auc": float(sm[sm.kind=='nested_honest'][sm.N==14].mean_auc.iloc[0]),
                  "auc_ci": [float(sm[sm.kind=='nested_honest'][sm.N==14].lo.iloc[0]),
                             float(sm[sm.kind=='nested_honest'][sm.N==14].hi.iloc[0])],
                  "frozen_leaky_auc": float(sm[sm.kind=='frozen_leaky_baseline'].mean_auc.iloc[0]),
                  "random_null_auc": float(sm[sm.kind=='random_gene_null'].mean_auc.iloc[0]),
                  "random_null_ci": [float(sm[sm.kind=='random_gene_null'].lo.iloc[0]),
                                     float(sm[sm.kind=='random_gene_null'].hi.iloc[0])]},
 "purity_HS_beta_before": bb, "purity_HS_beta_after": ba,
 "purity_attenuation_pct": 100*(bb-ba)/bb,
 "corr_state14_PurityProxy": float(stats.spearmanr(meta.state14, d3.PurityProxy).statistic),
 "corr_HS_PurityProxy": float(stats.pointbiserialr(HSv, d3.PurityProxy).statistic),
 "corr_state14_EpiScore": float(stats.spearmanr(meta.state14, d3.EpiScore).statistic),
}
with open(os.path.join(OUT, "a60_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2, default=str)

print("== gene-drop beta range over 14 drops:", summary["genedrop_beta_range"])
print("== nested CV (N=14) honest AUC:", summary["nestedcv_N14"])
print("== allele contrasts:")
for r in al: print("   ", r["contrast"], round(r["beta"],3), f"[{r['ci_lo']:.3f},{r['ci_hi']:.3f}] p={r['p']:.2e}")
print("== purity/diff: HS beta %.3f -> %.3f (attenuation %.1f%%); corr(state,purity)=%.3f corr(HS,purity)=%.3f corr(state,epi)=%.3f"
      % (summary["purity_HS_beta_before"], summary["purity_HS_beta_after"],
         summary["purity_attenuation_pct"], summary["corr_state14_PurityProxy"],
         summary["corr_HS_PurityProxy"], summary["corr_state14_EpiScore"]))
print("DONE")
