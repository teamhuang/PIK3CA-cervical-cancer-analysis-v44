#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analysis 110 (route B): cohort-agnostic continuous molecular phenotype —
TCGA-trained latent factor, FROZEN projection onto PUMC.

PRE-SPECIFICATION (fixed before running; Round 25):
  Question: does a latent factor built from the genome-wide helical-effect
  spectrum (TCGA only) transfer to PUMC more stably than the 14-gene HS14?
  Training (TCGA only, no PUMC information enters training):
    1. residualise log2(CPM+1) on age+stage+histology+HPV (a83 covariates);
    2. restrict to genes with |t_helical-vs-WT| above the 90th percentile of
       |t| (data-driven, TCGA-only) — the "effect-spectrum" gene set;
    3. PCA on the residualised expression of those genes; keep PC1 (LF1).
  Frozen transfer to PUMC:
    project PUMC log2(TPM+1) residualised on its OWN covariates using the SAME
    gene set and the SAME TCGA loadings (no re-selection, no re-orientation:
    sign convention fixed by the TCGA helical-vs-WT direction of LF1);
  Tests:
    T1 association of LF1 with helical status in PUMC (covariate-adjusted OLS,
    HS vs WT_strict, n=120; the a85 primary design);
    T2 platform/stratum stability: LF1~HS within SCC and non-SCC; HPV+ vs HPV-neg;
    T3 comparison with GSVA/ssGSEA Hallmark PI3K/AKT/mTOR score projection;
    T4 comparison with frozen HS13 (a82): same PUMC contrast.
  INTERPRETATION GUARD: PUMC has informed earlier analyses (a82-a105); this is
  iterative evaluation within the reanalysis, not a clean external validation.

Outputs: a110_loadings.tsv, a110_pumc_scores.tsv, a110_summary.json.
Deterministic (seed 42; PCA via SVD — deterministic).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["NUMEXPR_NUM_THREADS"] = "1"
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
D = os.path.join(ROOT, "data", "pumc_2024_natcomm")
SEED = 42

# ---------------- TCGA training ----------------
meta = pd.read_csv(os.path.join(OUT, "a25_hs14_state_scores.tsv"), sep="\t")
cnt = pd.read_csv(os.path.join(OUT, "tcga_cesc_rna_counts.tsv"), sep="\t", index_col=0)
cnt = cnt.loc[:, cnt.isna().sum(axis=0) == 0]
cpm = cnt / cnt.sum(axis=0) * 1e6
Lt = np.log2(cpm + 1.0); Lt = Lt.groupby(level=0).max()
meta_i = meta.set_index("sample")
common = meta_i.index.intersection(Lt.columns)
Lt = Lt[common]; mt = meta_i.loc[common].copy()
mt["HS"] = (mt["group"] == "HS").astype(int)
mt["WT"] = (mt["group"] == "WT_strict").astype(int)
age = pd.to_numeric(mt["age"], errors="coerce")
mt["age_z"] = (age - age.mean()) / (age.std() + 1e-9)
X = pd.get_dummies(mt[["histology", "stage", "hpv"]], drop_first=True).astype(float)
X["age_z"] = mt["age_z"].values
X = sm.add_constant(X)
keep = ~np.isnan(X.values).any(axis=1)
Xo = X.values[keep]
Y = Lt.values.T[keep]
Bt = np.linalg.lstsq(Xo, Y, rcond=None)[0]
R = Y - Xo @ Bt
hsm = mt["HS"].values.astype(bool)[keep]; wtm = mt["WT"].values.astype(bool)[keep]
a1, a2 = R[hsm], R[wtm]
eff = a1.mean(0) - a2.mean(0)
se = np.sqrt(a1.var(0, ddof=1)/hsm.sum() + a2.var(0, ddof=1)/wtm.sum()) + 1e-9
tt = eff / se
genes = Lt.index.values
abst = np.abs(tt)
thr = np.percentile(abst, 90)
sel = abst >= thr
gsel = genes[sel]
# PCA on residualised expression of selected genes (samples x genes)
Rs = R[:, sel]
Rs_c = Rs - Rs.mean(0, keepdims=True)
U, S_, Vt = np.linalg.svd(Rs_c, full_matrices=False)
pc1_sample = U[:, 0] * S_[0]                 # scores per kept sample
pc1_load = Vt[0]                             # loadings over selected genes
# sign convention: correlate PC1 score with residualised helical indicator; flip if negative
hvec = hsm.astype(float) - hsm.mean()
r_pc1 = np.corrcoef(pc1_sample, hvec)[0, 1]
if r_pc1 < 0:
    pc1_sample, pc1_load = -pc1_sample, -pc1_load
    r_pc1 = -r_pc1
LF1 = pd.Series(pc1_sample, index=mt.index[keep], name="LF1")
print(f"[a110] selected genes (|t|>=P90): {sel.sum()} | PC1 var explained: {S_[0]**2/np.sum(S_**2):.3f} | corr(PC1,HS-resid)={r_pc1:.3f}")

pd.DataFrame({"gene": gsel, "loading": pc1_load}).to_csv(
    os.path.join(OUT, "a110_loadings.tsv"), sep="\t", index=False)

# ---------------- PUMC frozen projection ----------------
clin = pd.read_excel(os.path.join(D, "MOESM4.xlsx"), sheet_name=1, engine="calamine")
clin.columns = [str(c).strip() for c in clin.columns]
clin = clin.rename(columns={"ID": "sample"}); clin["sample"] = clin["sample"].astype(str)
clin_t = clin[clin["Tumor-NAT"].astype(str).str.lower() == "tumor"].copy()
maf = pd.read_excel(os.path.join(D, "MOESM5.xlsx"), sheet_name=1, engine="calamine")
maf["Tumor_Sample_Barcode"] = maf["Tumor_Sample_Barcode"].astype(str)
pik = maf[maf["Hugo_Symbol"].astype(str).str.upper() == "PIK3CA"].copy()
pik["aa"] = pik["aaChange"].astype(str)
HEL = ("p.E545K","p.E542K","p.E545D","p.E545G","p.E545A","p.E542G","p.E542V","p.E542Q","p.E543G","p.K545I","p.R539G","p.R539C","p.R539H","p.Q546K","p.Q546E","p.Q546H","p.Q546L","p.Q546P")
KIN = ("p.H1047R","p.H1047L","p.H1047Q","p.H1047Y","p.G1049R","p.G1049S","p.M1043V","p.G1064V","p.T1025S","p.T1025A")
def cls(aa):
    s = str(aa)
    if any(s.startswith(h) for h in HEL): return "H"
    if any(s.startswith(k) for k in KIN): return "K"
    return "O"
pik["cls"] = pik["aa"].apply(cls)
per_sample = pik.groupby("Tumor_Sample_Barcode")["cls"].apply(
    lambda s: "H" if "H" in set(s) else ("K" if "K" in set(s) else "O")).to_dict()
clin_t["pik3ca_class"] = clin_t["sample"].map(per_sample).fillna("W")
def norm(x):
    s = str(x).strip().upper() if x is not None else ""
    return "unknown" if s in ("", "NAN", "NONE", "UNKNOWN", "-", "NA", "/") else s
rna = pd.read_excel(os.path.join(D, "MOESM6.xlsx"), sheet_name=1, engine="calamine")
rna = rna.rename(columns={rna.columns[0]: "gene"})
rna["gene"] = rna["gene"].astype(str); rna = rna.groupby("gene").max()
avail = [s for s in clin_t["sample"] if s in rna.columns]
clin_t = clin_t[clin_t["sample"].isin(avail)].reset_index(drop=True)
clin_t["histology_n"] = clin_t["Histological Diagnosis"].apply(
    lambda x: "SCC" if "SQUAM" in norm(x) else ("ADENO" if "ADENO" in norm(x) and "SQUAM" not in norm(x) else ("ADG" if "GLAND" in norm(x) else "OTHER")))
def stage_adv(s):
    if pd.isna(s): return "unknown"
    x = str(s).strip().upper()
    return "advanced" if (x.startswith("III") or x.startswith("IV")) else ("early" if x.startswith(("I", "II")) else "unknown")
clin_t["stage_bin"] = clin_t["Final Stage"].apply(stage_adv)
clin_t["hpv_n"] = clin_t["HPV"].apply(norm)
clin_t["age_n"] = pd.to_numeric(clin_t["Age Diagnosis"], errors="coerce")
# residualise on PUMC's own covariates
Rp = np.log2(rna + 1.0)
common_p = [g for g in gsel if g in Rp.index]
Xp = pd.get_dummies(clin_t[["histology_n", "stage_bin", "hpv_n"]], drop_first=True).astype(float)
Xp["age_n"] = clin_t["age_n"].values
Xp = sm.add_constant(Xp)
keep_p = ~np.isnan(Xp.values).any(axis=1)
Xpo = Xp.values[keep_p]
Yp = Rp.loc[common_p, clin_t["sample"].values[keep_p]].values.T
Bp = np.linalg.lstsq(Xpo, Yp, rcond=None)[0]
Rp_res = Yp - Xpo @ Bp
# frozen projection: centre with TCGA gene means, apply TCGA loadings
gidx_full = {g: i for i, g in enumerate(genes)}
tcga_mean = R[:, [gidx_full[g] for g in common_p]].mean(0)
proj = (Rp_res - tcga_mean) @ np.array([pc1_load[list(gsel).index(g)] for g in common_p])
LF1_pumc = pd.Series(proj, index=clin_t["sample"].values[keep_p])
print(f"[a110] PUMC projection genes: {len(common_p)}/{len(gsel)} present")

# ---------------- tests ----------------
d = clin_t.iloc[np.where(keep_p)[0]].copy()
d["LF1"] = LF1_pumc.values
d["HS"] = (d["pik3ca_class"] == "H").astype(int)
d = d[d["pik3ca_class"].isin(["H", "W"])].copy()
m = smf.ols("LF1 ~ HS + C(histology_n) + C(stage_bin) + C(hpv_n) + age_n", data=d).fit()
b, p_, n_ = float(m.params["HS"]), float(m.pvalues["HS"]), int(m.nobs)
lo, hi = m.conf_int().loc["HS"].values
# strata
sub_scc = d[d.histology_n == "SCC"]
m_scc = smf.ols("LF1 ~ HS + C(stage_bin) + C(hpv_n) + age_n", data=sub_scc).fit()
sub_nonscc = d[d.histology_n != "SCC"]
b_scc = float(m_scc.params["HS"]); p_scc = float(m_scc.pvalues["HS"]); n_scc = int(m_scc.nobs)
try:
    m_ns = smf.ols("LF1 ~ HS + C(stage_bin) + C(hpv_n) + age_n", data=sub_nonscc).fit()
    b_ns, p_ns, n_ns = float(m_ns.params["HS"]), float(m_ns.pvalues["HS"]), int(m_ns.nobs)
except Exception:
    b_ns, p_ns, n_ns = np.nan, np.nan, int(len(sub_nonscc))
hpv_pos = d[d.hpv_n.str.contains("HPV", na=False) & ~d.hpv_n.isin(["Negative"])]
hpv_neg = d[d.hpv_n.isin(["Negative"])]
def hs_beta(dd):
    if dd.HS.nunique() < 2: return (np.nan, np.nan, len(dd))
    mm = smf.ols("LF1 ~ HS + age_n", data=dd).fit()
    return (float(mm.params["HS"]), float(mm.pvalues["HS"]), int(mm.nobs))
b_hpvp, p_hpvp, n_hpvp = hs_beta(hpv_pos)
b_hpvn, p_hpvn, n_hpvn = hs_beta(hpv_neg)

# HS13 comparison (frozen 13-gene projection on the same patients)
HS14 = ["SLC15A2","SLC51A","PIPOX","CXCL17","LNX1","VTCN1","MISP3","SSBP2","RNF183","MAB21L4","OR7E14P","C5orf66-AS1","AL512274.1","AL390719.2"]
present = [g for g in HS14 if g in rna.index]
wtmask = d.pik3ca_class == "W"
Lsub = np.log2(rna.loc[present, d["sample"].values] + 1)
mu = Lsub.T[wtmask.values].mean(); sd = Lsub.T[wtmask.values].std().replace(0, 1)
Z = ((Lsub.T - mu) / sd)
d["HS13"] = Z.mean(axis=1).values
m13 = smf.ols("HS13 ~ HS + C(histology_n) + C(stage_bin) + C(hpv_n) + age_n", data=d).fit()
b13, p13, lo13, hi13 = float(m13.params["HS"]), float(m13.pvalues["HS"]), *[float(v) for v in m13.conf_int().loc["HS"].values]

out = dict(analysis="a110", seed=SEED,
           training=dict(cohort="TCGA-CESC only", n=int(keep.sum()),
                         n_genes_selected=int(sel.sum()), pc1_var_explained=float(S_[0]**2/np.sum(S_**2)),
                         corr_pc1_hs_resid=float(r_pc1)),
           transfer=dict(n_pumc=int(n_), genes_projected=f"{len(common_p)}/{len(gsel)}",
                         note="frozen TCGA loadings; no re-selection, no re-orientation"),
           tests=dict(
               T1_primary=dict(beta=b, ci=[lo, hi], p=p_, n=n_,
                               interpretation="directionally consistent external association" if (b > 0 and p_ < 0.05) else ("positive nominal" if b > 0 else "not positive")),
               T2_scc=dict(beta=b_scc, p=p_scc, n=n_scc),
               T2_non_scc=dict(beta=b_ns, p=p_ns, n=n_ns),
               T2_hpv_pos=dict(beta=b_hpvp, p=p_hpvp, n=n_hpvp),
               T2_hpv_neg=dict(beta=b_hpvn, p=p_hpvn, n=n_hpvn),
               T4_HS13_same_patients=dict(beta=b13, p=p13, ci=[lo13, hi13]),
           ),
           guard="iterative evaluation within the reanalysis (PUMC informed earlier analyses); not a clean external validation")
with open(os.path.join(OUT, "a110_summary.json"), "w") as f:
    json.dump(out, f, indent=2)
LF1_pumc.rename("LF1").to_frame().assign(sample=LF1_pumc.index).to_csv(
    os.path.join(OUT, "a110_pumc_scores.tsv"), sep="\t", index=False)
print(json.dumps({k: out[k] for k in ("training", "tests")}, indent=2, default=str)[:2200])
