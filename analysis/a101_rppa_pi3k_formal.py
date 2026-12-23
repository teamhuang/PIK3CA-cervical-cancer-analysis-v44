#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analysis 101 (P1-10): FORMAL pre-specified RPPA PI3K/AKT/mTOR-axis test.

Pre-registration (fixed BEFORE running this script; recorded in
Statistical_audit_log_v11.md Round 20 BEFORE execution):

PURPOSE. Decide whether the TCGA-CESC RPPA protein layer can serve as an
orthogonal PI3K-pathway anchor for the HS14 helical-associated state. This is
the decision-critical item P1-10 (CM vs Route B).

DATA. analysis/a24_rppa_case_matrix.tsv (GDC re-processed MDA RPPA, 172 cases,
489 non-null antibodies). a23 is a failed aliquot-mapping attempt (all n=0) and
is excluded from evidence. Genotype groups + covariates: a21_n1_state_scores.tsv
(identical denominator rules to a25: HS vs WT_strict only; AMP/OTHER/KD
excluded from the contrast). Composition/purity scores re-computed with the
exact a60 marker panels (Immune/Stromal/Epi z-scores) from the same
tcga_cesc_rna_counts.tsv expression matrix, restricted to patients present in
the RPPA matrix.

PRE-SPECIFIED PI3K/AXIS FAMILY (17 antibodies; every proteinaceous readout on
the canonical PI3K-AKT-mTOR axis present in the panel):
  AKT_pS473, AKT_pT308, MTOR_pS2448, P70S6K_pT389, S6_pS235S236, S6_pS240S244,
  4EBP1_pS65, 4EBP1_pT37T46, 4EBP1_pT70, PRAS40_pT246, NDRG1_pT346,
  GSK3ALPHABETA_pS21S9, GSK3_pS9, PDK1_pS241, RICTOR_pT1135, TUBERIN_pT1462,
  AMPKALPHA_pT172.
Direction-of-interest for "pathway activation": positive delta (HS > WT).

PRE-SPECIFIED TESTS (per antibody):
  T1 raw HS-vs-WT: Welch t on log2 RPPA values, HS vs WT_strict.
  T2 covariate-adjusted: OLS protein ~ HS + C(histology) + C(stage) + C(hpv)
     + age_z (the a25/a60 primary covariate set; no composition terms).
  T3 purity-adjusted: T2 + ImmuneScore + StromalScore + EpiScore (the a60
     marker panels; NOT the antibody panel's own composition proxies).
  Multiple testing: Benjamini-Hochberg WITHIN the 17-antibody family, per test
     (T1/T2/T3 separately). Family is pre-specified; no post-hoc antibodies.
  T4 composite activity score: mean z of the 17 phosphorylated (p-) antibodies
     (11 p-sites on the canonical activation axis; see PHOSPHO list), tested
     with the same T1-T3 models.
  T5 state correlation: Spearman rho(state_score, protein) raw and partial
     (composition-adjusted, on OLS residuals of protein and state on the T3
     covariates) for each family member.

PRE-REGISTERED DECISION RULE (all-or-nothing, fixed before the run):
  The RPPA layer counts as a POSITIVE orthogonal PI3K anchor iff BOTH:
    (a) >= 1 family phospho-site is BH-significant (q < 0.05) in T3 with
        positive adjusted beta; AND
    (b) the composite activity score T3 is BH-significant (q < 0.05,
        family size 3: {T1, T3, T5-partial} for the composite) with positive
        adjusted beta.
  Otherwise the protein layer is classified as: NEGATIVE (no activation
  signal) or DIRECTION-DISCORDANT (if composite beta < 0 at nominal p<0.05).

REPRODUCIBILITY. Seed fixed (42, unused but pinned); BLAS/OMP threads = 1
before numpy import; deterministic OLS/perm tests only; outputs
  a101_rppa_pi3k_formal.tsv (per-antibody T1-T5),
  a101_rppa_composite.tsv (composite scores),
  a101_summary.json (headline numbers + decision-rule verdict).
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
SEED = 42

# ---------------------------------------------------------------- inputs
rppa = pd.read_csv(os.path.join(OUT, "a24_rppa_case_matrix.tsv"), sep="\t", index_col=0)
rppa = rppa[rppa.index.notna()]
rppa.index = rppa.index.astype(str)
meta = pd.read_csv(os.path.join(OUT, "a21_n1_state_scores.tsv"), sep="\t")

# ---------------------------------------------------------------- a60 composition scores (exact panels)
IMMUNE = ["PTPRC","CD2","CD3D","CD3E","CD8A","CD4","LCK","CSF1R","CD68","ITGAM",
          "LCP1","IKZF1","CCL19","CD79A","HLA-A","HLA-B","HLA-C","B2M","GZMA","PRF1","TAP1"]
STROMAL = ["COL1A1","COL1A2","COL3A1","ACTA2","TAGLN","THY1","VIM","FAP","LUM","DCN",
           "POSTN","SPARC","FN1","MMP2"]
EPI = ["EPCAM","CDH1","KRT5","KRT14","KRT6A","TP63","KRT7","KRT19"]

cnt = pd.read_csv(os.path.join(OUT, "tcga_cesc_rna_counts.tsv"), sep="\t", index_col=0)
gidx = {g: i for i, g in enumerate(cnt.index)}
cpm = cnt / cnt.sum(axis=0).values * 1e6
L = np.log2(cpm.values + 1.0)
L = np.nan_to_num(L, nan=0.0, posinf=0.0, neginf=0.0)
samples = list(cnt.columns)

def sig_score(names, keep_samples):
    idx = [gidx[g] for g in names if g in gidx]
    sub = L[np.ix_(idx, [samples.index(s) for s in keep_samples])]
    Zs = (sub - sub.mean(axis=1, keepdims=True)) / (sub.std(axis=1, ddof=1, keepdims=True) + 1e-9)
    return Zs.mean(axis=0), len(idx)

# ---------------------------------------------------------------- pre-specified family
FAM = ["AKT_pS473", "AKT_pT308", "MTOR_pS2448", "P70S6K_pT389",
       "S6_pS235S236", "S6_pS240S244", "4EBP1_pS65", "4EBP1_pT37T46", "4EBP1_pT70",
       "PRAS40_pT246", "NDRG1_pT346", "GSK3ALPHABETA_pS21S9", "GSK3_pS9",
       "PDK1_pS241", "RICTOR_pT1135", "TUBERIN_pT1462", "AMPKALPHA_pT172"]

# ---------------------------------------------------------------- assemble analysis frame
patients = [p for p in rppa.columns if p in set(meta.patient)]
d = meta.set_index("patient").loc[patients].copy()
# PRE-SPECIFIED CONTRAST UNITS: HS vs WT_strict ONLY (a25/a96 rule: AMP / OTHER /
# KD never enter the helical-vs-WT model). T1-T3 use d_contrast; T5 state
# correlations use all RPPA-covered patients (state score is continuous).
d_contrast = d[d["group"].isin(["HS", "WT_strict"])].copy().reset_index()
keep_samples = list(d["sample"])  # expression sample == patient for TCGA bulk (a25 1:1)
imm, ni = sig_score(IMMUNE, keep_samples)
str_, ns = sig_score(STROMAL, keep_samples)
epi, ne = sig_score(EPI, keep_samples)
d["ImmuneScore"], d["StromalScore"], d["EpiScore"] = imm, str_, epi
d["HS"] = (d["group"] == "HS").astype(int)
d = d.reset_index()
dc = d_contrast.assign(**{a: d_contrast.patient.map(rppa.loc[a]) for a in FAM})
dc["ImmuneScore"] = dc.patient.map(dict(zip(d.patient, d.ImmuneScore)))
dc["StromalScore"] = dc.patient.map(dict(zip(d.patient, d.StromalScore)))
dc["EpiScore"] = dc.patient.map(dict(zip(d.patient, d.EpiScore)))
dc["HS"] = (dc["group"] == "HS").astype(int)
missing = [a for a in FAM if a not in rppa.index]
assert not missing, f"pre-specified family members missing from matrix: {missing}"

PHOSPHO = [a for a in FAM if "_p" in a or a.startswith("p")]  # 14 phosphorylated
BASE_F = "PROT ~ HS + C(histology) + C(stage) + C(hpv) + age_z"
ADJ_F = BASE_F + " + ImmuneScore + StromalScore + EpiScore"

def ab_var(ab):
    """Formula-safe column name for an antibody (leading digit breaks patsy)."""
    return "ab_" + ab.replace("-", "_").replace(".", "_").replace("/", "_")

def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p); ranked = p[o] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0, 1); return out

def fit_models(ab, data):
    """T1 raw Welch t; T2 covariate-adjusted; T3 purity-adjusted."""
    v = ab_var(ab)
    sub = data.dropna(subset=[ab, "HS"])
    hs = sub.loc[sub.HS == 1, ab].values; wt = sub.loc[sub.HS == 0, ab].values
    t, p1 = stats.ttest_ind(hs, wt, equal_var=False)
    m2 = smf.ols(BASE_F.replace("PROT", v), data=sub.rename(columns={ab: v})).fit()
    m3 = smf.ols(ADJ_F.replace("PROT", v), data=sub.rename(columns={ab: v})).fit()
    return dict(antibody=ab, n=int(len(sub)), n_HS=int((sub.HS == 1).sum()),
                n_WT=int((sub.HS == 0).sum()),
                delta_raw=float(hs.mean() - wt.mean()), welch_p=float(p1),
                beta_cov=float(m2.params["HS"]), p_cov=float(m2.pvalues["HS"]),
                beta_adj=float(m3.params["HS"]), p_adj=float(m3.pvalues["HS"]),
                n_adj=int(m3.nobs))

rows = [fit_models(a, dc) for a in FAM]
res = pd.DataFrame(rows)

# one merged frame carrying ALL family antibodies (used by T5 / composite)
d_all = d.assign(**{a: d.patient.map(rppa.loc[a]) for a in FAM})

# T3 family BH
res["q_adj"] = bh(res.p_adj.values)
res["q_cov"] = bh(res.p_cov.values)
res["q_raw"] = bh(res.welch_p.values)

# ---------------------------------------------------------------- T5 state correlations
state_map = dict(zip(d.patient, d.state_score))
cov_adj = d.copy()
t5 = []
for a in FAM:
    v = ab_var(a)
    sub = d_all.dropna(subset=[a, "state_score"])
    rho, rp = stats.spearmanr(sub[a], sub.state_score)
    # partial: residualise protein and state on T3 covariates (numeric part of OLS)
    sub2 = d_all.dropna(subset=[a, "state_score", "age_z"]).rename(columns={a: v}).copy()
    sub2["state_res_target"] = sub2.state_score
    mp = smf.ols(f"{v} ~ ImmuneScore + StromalScore + EpiScore + C(histology) + C(stage) + C(hpv) + age_z", data=sub2).fit()
    ms = smf.ols("state_res_target ~ ImmuneScore + StromalScore + EpiScore + C(histology) + C(stage) + C(hpv) + age_z", data=sub2).fit()
    rho_p, rp_p = stats.spearmanr(mp.resid, ms.resid)
    t5.append(dict(antibody=a, n=int(len(sub)), rho_state=float(rho), p_state=float(rp),
                   rho_state_adj=float(rho_p), p_state_adj=float(rp_p)))
t5 = pd.DataFrame(t5)
res = res.merge(t5, on="antibody", suffixes=("", "_t5"))
res["q_state_adj"] = bh(res.p_state_adj.values)

# ---------------------------------------------------------------- T4 composite activity score
comp = rppa.loc[PHOSPHO].T.copy()
comp = comp.groupby(level=0).mean()  # safety dedupe
z = (comp - comp.mean()) / (comp.std(ddof=1) + 1e-9)
comp_score = z.mean(axis=1)
d2 = dc.set_index("patient")
d2["comp_act"] = d2.index.map(comp_score)
d2 = d2.reset_index()
hs = d2.loc[d2.HS == 1, "comp_act"].dropna(); wt = d2.loc[d2.HS == 0, "comp_act"].dropna()
t, p1c = stats.ttest_ind(hs, wt, equal_var=False)
m2c = smf.ols("comp_act ~ HS + C(histology) + C(stage) + C(hpv) + age_z", data=d2.dropna(subset=["comp_act"])).fit()
m3c = smf.ols("comp_act ~ HS + C(histology) + C(stage) + C(hpv) + age_z + ImmuneScore + StromalScore + EpiScore", data=d2.dropna(subset=["comp_act"])).fit()
m5c = smf.ols("state_score ~ comp_act + ImmuneScore + StromalScore + EpiScore + C(histology) + C(stage) + C(hpv) + age_z", data=d2.dropna(subset=["comp_act"])).fit()
rho_c, rp_c = stats.spearmanr(d2.dropna(subset=["comp_act"]).comp_act,
                              d2.dropna(subset=["comp_act"]).state_score)
comp_tab = pd.DataFrame([dict(
    composite="PI3K_activity_14p", n=len(hs) + len(wt), n_HS=int(len(hs)), n_WT=int(len(wt)),
    delta_raw=float(hs.mean() - wt.mean()), welch_p=float(p1c),
    beta_cov=float(m2c.params["HS"]), p_cov=float(m2c.pvalues["HS"]),
    beta_adj=float(m3c.params["HS"]), p_adj=float(m3c.pvalues["HS"]),
    rho_state=float(rho_c), p_state=float(rp_c),
    beta_state_from_comp=float(m5c.params["comp_act"]),
    p_state_from_comp=float(m5c.pvalues["comp_act"]))])
# composite family: {T1, T3, T5(partial ~ beta_state_from_comp)}, BH over 3
comp_p = np.array([comp_tab.welch_p.values[0], comp_tab.p_adj.values[0], comp_tab.p_state_from_comp.values[0]])
comp_tab["q_family3"] = bh(comp_p)[None][0] if False else None
comp_tab.loc[0, "q_welch"], comp_tab.loc[0, "q_adj"], comp_tab.loc[0, "q_state"] = bh(comp_p)

# ---------------------------------------------------------------- decision rule
sig_t3_pos = res[(res.q_adj < 0.05) & (res.beta_adj > 0)]
cond_a = len(sig_t3_pos) >= 1
comp_q_adj = float(comp_tab.q_adj.values[0]); comp_beta_adj = float(comp_tab.beta_adj.values[0])
cond_b = (comp_q_adj < 0.05) and (comp_beta_adj > 0)
if cond_a and cond_b:
    verdict = "POSITIVE_ORTHOGONAL_ANCHOR"
elif comp_beta_adj < 0 and comp_tab.p_adj.values[0] < 0.05:
    verdict = "DIRECTION_DISCORDANT"
else:
    verdict = "NEGATIVE_NO_ACTIVATION_SIGNAL"

summary = dict(
    analysis="a101", preregistration="Statistical_audit_log_v11.md Round 20 (fixed before run)",
    n_patients=int(len(patients)),
    n_contrast=int(len(dc)), n_HS=int((dc.HS == 1).sum()), n_WT=int((dc.HS == 0).sum()),
    n_state_corr=int(d.patient.isin(rppa.columns).sum()),
    family_size=len(FAM), n_phospho=len(PHOSPHO),
    decision_rule=dict(
        cond_a=">=1 family phospho-site BH q<0.05 in purity-adjusted T3 with positive beta",
        cond_a_met=bool(cond_a), cond_a_hits=sig_t3_pos.antibody.tolist(),
        cond_b="composite activity T3 BH q<0.05 (family of 3) with positive beta",
        cond_b_met=bool(cond_b)),
    verdict=verdict,
    composite=dict(beta_adj=comp_beta_adj, p_adj=float(comp_tab.p_adj.values[0]),
                   q_adj=comp_q_adj, delta_raw=float(comp_tab.delta_raw.values[0]),
                   welch_p=float(comp_tab.welch_p.values[0]),
                   rho_state=float(rho_c), p_state=float(rp_c),
                   beta_state_from_comp=float(m5c.params["comp_act"]),
                   p_state_from_comp=float(m5c.pvalues["comp_act"])),
    composition_panels=dict(immune_n=ni, stromal_n=ns, epi_n=ne),
    seed=SEED)

res.to_csv(os.path.join(OUT, "a101_rppa_pi3k_formal.tsv"), sep="\t", index=False)
comp_tab.to_csv(os.path.join(OUT, "a101_rppa_composite.tsv"), sep="\t", index=False)
with open(os.path.join(OUT, "a101_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print("\n== family T3 (purity-adjusted), sorted by p ==")
print(res.sort_values("p_adj")[["antibody", "n", "delta_raw", "welch_p", "beta_cov",
      "p_cov", "beta_adj", "p_adj", "q_adj", "rho_state", "p_state", "rho_state_adj",
      "p_state_adj", "q_state_adj"]].to_string(index=False))
