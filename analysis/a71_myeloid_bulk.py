#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A71 — patient-scale myeloid test in the 304-sample TCGA-CESC bulk. The scRNA
myeloid analysis was n=6/12 patients (underpowered). Here we test the same
hypothesis (higher helical state -> lower myeloid representation) in the largest
available patient-level cohort, with a dedicated macrophage/pan-myeloid marker
score, adjusted for tumour epithelial/stromal content and overall lymphoid signal,
so it is not simply the reciprocal of purity. Report direction/CI/p honestly
whichever way it falls; a powered null further supports the "hypothesis, not
finding" framing, a powered negative would strengthen it.
Outputs: a71_myeloid_bulk.tsv, a71_summary.json
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
rng = np.random.default_rng(42)

meta = pd.read_csv(os.path.join(OUT, "a25_hs14_state_scores.tsv"), sep="\t")
meta["HS"] = (meta.group == "HS").astype(int)
meta["KINASE"] = (meta.group == "KD").astype(int)
meta["OTHER"] = (meta.group == "OTHER").astype(int)
cnt = pd.read_csv(os.path.join(OUT, "tcga_cesc_rna_counts.tsv"), sep="\t", index_col=0)
cnt = cnt.select_dtypes(include=[np.number]).astype("float32").groupby(level=0).max()
cnt = cnt[meta["sample"].astype(str).tolist()]
cpm = cnt / cnt.sum(0).values * 1e6
L = np.log2(cpm.values + 1.0); L = np.nan_to_num(L)
gidx = {g: i for i, g in enumerate(cnt.index.astype(str).tolist())}
def score(names):
    idx = [gidx[g] for g in names if g in gidx]
    Z = (L[idx] - L[idx].mean(1, keepdims=True)) / (L[idx].std(1, ddof=1, keepdims=True) + 1e-9)
    return Z.mean(0), len(idx)

MAC = ["CSF1R","CD68","CD163","MRC1","MSR1","TYROBP","AIF1","FCGR1A","LYZ","CD14","SPI1","MERTK","MAFB","FCN1","C1QA","C1QB","C1QC","VSIG4","GAS6","MRC2","CD86","ITGAM"]
PANMYE = MAC + ["S100A8","S100A9","CEBPA","CSF3R","FCGR3A","ANPEP","CD33"]
LYMPH = ["CD3D","CD3E","CD8A","MS4A1","GNLY","KLRD1","NKG7","IL7R"]
IMM = ["PTPRC","CD2","CD3D","CD3E","CD8A","CD4","LCK","CSF1R","CD68","ITGAM","LCP1","IKZF1","CCL19","CD79A","HLA-A","HLA-B","B2M","GZMA","PRF1","TAP1"]
STROM = ["COL1A1","COL1A2","COL3A1","ACTA2","TAGLN","THY1","VIM","FAP","LUM","DCN","POSTN","SPARC","FN1","MMP2"]
EPI = ["EPCAM","CDH1","KRT5","KRT14","KRT6A","TP63","KRT7","KRT19"]
for nm, pan in [("mac_score",MAC),("panmye_score",PANMYE),("lymph_score",LYMPH),("ImmuneScore",IMM),("StromalScore",STROM),("EpiScore",EPI)]:
    meta[nm], meta[nm+"_n"] = score(pan)
meta["EstimatePurity"] = -(meta.ImmuneScore + meta.StromalScore)

rows = []
def add(model, term, dat, form):
    m = smf.ols(form, data=dat).fit()
    b = float(m.params[term]); se = float(m.bse[term]); ci = b + np.array([-1,1])*1.959963985*se
    rows.append(dict(model=model, outcome=form.split("~")[0].strip(), term=term, beta=b, se=se,
                     ci_lo=ci[0], ci_hi=ci[1], p=float(m.pvalues[term]), n=int(m.nobs),
                     r2=float(m.rsquared), covars="hist+stage+hpv+age" ))

D = meta.dropna(subset=["mac_score","EpiScore","lymph_score","state14"])
cov = "C(histology) + C(stage) + C(hpv) + age_z"
# raw: does helical genotype raise/lower myeloid score?
add("mac~HS_raw", "HS", D, f"mac_score ~ HS + {cov}")
add("mac~HS_adj_epi_strom_lymph", "HS", D, f"mac_score ~ HS + {cov} + EpiScore + StromalScore + lymph_score")
add("panmye~HS_adj", "HS", D, f"panmye_score ~ HS + {cov} + EpiScore + StromalScore + lymph_score")
# continuous state vs myeloid
add("mac~state14_adj", "state14", D, f"mac_score ~ state14 + {cov} + EpiScore + StromalScore + lymph_score")
# allele pattern (KD/OTHER) same adjusted model
Dc = D.copy(); Dc["group"] = pd.Categorical(Dc.group, categories=["WT_strict","HS","KD","OTHER"])
mg = smf.ols(f"mac_score ~ C(group) + {cov} + EpiScore + StromalScore + lymph_score", data=Dc).fit()
for lab,term in [("HS","C(group)[T.HS]"),("KD","C(group)[T.KD]"),("OTHER","C(group)[T.OTHER]")]:
    rows.append(dict(model="mac~group_adj", outcome="mac_score", term=lab, beta=float(mg.params[term]),
        se=float(mg.bse[term]), ci_lo=float(mg.params[term]-1.96*mg.bse[term]), ci_hi=float(mg.params[term]+1.96*mg.bse[term]),
        p=float(mg.pvalues[term]), n=int(mg.nobs), r2=float(mg.rsquared), covars="hist+stage+hpv+age+epi+strom+lymph"))
# Spearman state vs mac, + partial adj EpiScore
rho = stats.spearmanr(D.state14, D.mac_score)
rows.append(dict(model="spearman_state_mac", outcome="na", term="rho", beta=float(rho.statistic), se=np.nan,
    ci_lo=np.nan, ci_hi=np.nan, p=float(rho.pvalue), n=int(len(D)), r2=np.nan, covars="unadjusted"))
# descriptive group means
gm = D.groupby("group").mac_score.mean().to_dict()

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "a71_myeloid_bulk.tsv"), sep="\t", index=False)
key = {r["model"]+":"+r["term"]: dict(beta=r["beta"], ci=[r["ci_lo"],r["ci_hi"]], p=r["p"], n=r["n"]) for _, r in df.iterrows()}
summ = {"n_samples": int(len(D)), "group_mac_means": {k: float(v) for k,v in gm.items()},
        "mac_n_genes": int(D["mac_score_n"].iloc[0]), "key_tests": key,
        "interpretation": "patient-scale (n~304) test of the myeloid hypothesis vs the underpowered scRNA n=6/12"}
with open(os.path.join(OUT, "a71_summary.json"), "w") as fh: json.dump(summ, fh, indent=2, default=str)
print(df.to_string(index=False))
print("group mac means:", {k: round(v,3) for k,v in gm.items()})
print("DONE a71")
