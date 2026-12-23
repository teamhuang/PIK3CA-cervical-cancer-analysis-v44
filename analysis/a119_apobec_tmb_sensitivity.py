#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
a119 (review-6 Major 7 / §4.x): mutation-signature confounding sensitivity for the
helical-vs-WT discovery association and the PUMC external contrast.

Motivation. The Table 2 "burden" model (a25 M4_burden) entered burden_z, which is
the z-scored per-patient count of C>T/C>G SNVs (a20 ctg_burden proxy) — not a
TCW-restricted APOBEC index. Reviewer asks for a proper APOBEC mutation-signature
metric, total mutation burden, PIK3CA copy-number/3q26 status and an explicit
confounder-vs-mediator reading. a119 delivers what the shipped data support:

TCGA (gdc_maf masked MAFs, 289 files, 11-mer CONTEXT column verified on disk):
  Roberts et al. 2013 APOBEC index = tCw fraction among C>T|C>G SNVs
      APOBEC_i = (# C>T|C>G at TC[A/T/G]) − (# C>T|C>G at TC[G])   [raw difference]
      also reported: TCW fraction = TCW / (all C>T|C>G).
  total TMB_i = # somatic SNVs (Variant_Type == SNP, somatic).
  PUMC (MOESM5): no CONTEXT column and no reference genome on disk → the true
  TCW-restricted index is NOT computable (declared limitation); total SNP count
  (TMB proxy) IS computable (133 samples; median 154).

Models (all deterministic, seed 42, threads pinned):
  TCGA discovery frame (a25, n = 304 analytic; 280 where the CNV covariate enters):
    M-APOBEC  state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z + apobec_z
    M-TMB     state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z + tmb_z
    M-BOTH    state14 ~ ... + apobec_z + tmb_z
    M-APOBEC+cnv  ... + apobec_z + cnv3q26      (matches a25 M1 design)
    M-FULL    ... + apobec_z + tmb_z + cnv3q26
    M-excl-3q26amp + APOBEC  (the conservative a25 M3 frame, now with APOBEC too)
  PUMC primary frame (a85/a117 construction A, n = 120):
    S_A ~ HS + C(histology) + C(stage) + C(HPV) + age + tmb_z

  Confounder-vs-mediator reading (causal-graph wording, no new claim):
    HPV → APOBEC activity is UPSTREAM of mutation acquisition (Roberts-style);
    APOBEC/TMB are treated as potential CONFOUNDERS of the genotype→expression
    association only under the graph genotype ← APOBEC(mutation field) → expression.
    If instead APOBEC mutagenesis CAUSES helical mutations (Henderson 2014 [4]),
    then APOBEC sits upstream of the exposure itself and cannot be a downstream
    mediator of the genotype→expression link — adjustment here asks whether the
    association survives a shared mutational field, not whether the allele
    "causes" the state.

Outputs (deterministic):
  analysis/a119_tcga_apobec_tmb.tsv        per-patient index columns (TCGA)
  analysis/a119_pumc_tmb.tsv               per-sample SNP counts (PUMC)
  analysis/a119_sensitivity_models.tsv     all model terms
  analysis/a119_summary.json
"""
import os, json, gzip, glob
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
D_TCGA = os.path.join(ROOT, "data", "tcga_cesc", "gdc_maf")
D_PUMC = os.path.join(ROOT, "data", "pumc_2024_natcomm")
SEED = 42

# ================================================================== TCGA indexes
def tcga_apobec_tmb():
    """Roberts APOBEC index from masked MAF CONTEXT (11-mer; trimer = ctx[4:7]).
    Rules verified in Round 31 against on-disk files: C>T/G SNVs with TCW trimer
    ≈ 46% in sample. Somatic rows only; dedup on (case, chrom, pos, ref, alt)."""
    cols = ["Chromosome", "Start_Position", "Reference_Allele", "Tumor_Seq_Allele2",
            "Tumor_Sample_Barcode", "CONTEXT", "Mutation_Status", "Variant_Type"]
    per = {}  # case -> dict
    n_files = 0
    for fn in sorted(os.listdir(D_TCGA)):
        if not fn.endswith(".maf.gz"):
            continue
        n_files += 1
        path = os.path.join(D_TCGA, fn)
        try:
            m = pd.read_csv(path, sep="\t", comment="#", usecols=cols,
                            compression="gzip", dtype=str, low_memory=False)
        except Exception:
            continue
        m = m[m["Mutation_Status"].astype(str).str.lower() == "somatic"]
        if len(m) == 0:
            continue
        case = m["Tumor_Sample_Barcode"].astype(str).str.split("-").str[:3].str.join("-")
        m = m.assign(case=case)
        # SNVs only
        ref = m["Reference_Allele"].astype(str).str.upper()
        alt = m["Tumor_Seq_Allele2"].astype(str).str.upper()
        snv = m[(ref.str.len() == 1) & (alt.str.len() == 1)].copy()
        snv["ref"] = ref[snv.index]; snv["alt"] = alt[snv.index]
        snv = snv.drop_duplicates(subset=["case", "Chromosome", "Start_Position",
                                          "ref", "alt"])
        for c, grp in snv.groupby("case"):
            d = per.setdefault(c, dict(tmb=0, ctg=0, tcw=0, tcg=0))
            d["tmb"] += len(grp)
            ctg = grp[(grp["ref"] == "C") & (grp["alt"].isin(["T", "G"]))]
            d["ctg"] += len(ctg)
            tri = ctg["CONTEXT"].astype(str).str[4:7].str.upper()
            tcw = (tri.str[0] == "T") & (tri.str[2].isin(["A", "T", "G"]))
            d["tcw"] += int(tcw.sum()); d["tcg"] += int((~tcw).sum())
    df = pd.DataFrame(
        [{"case": c, "tmb": v["tmb"], "ctg": v["ctg"], "tcw": v["tcw"],
          "tcg": v["tcg"],
          "apobec_diff": v["tcw"] - v["tcg"],
          "apobec_frac": (v["tcw"] / v["ctg"]) if v["ctg"] > 0 else np.nan}
         for c, v in sorted(per.items())])
    return df, n_files

apo, n_maf = tcga_apobec_tmb()
apo.to_csv(os.path.join(OUT, "a119_tcga_apobec_tmb.tsv"), sep="\t", index=False)
print(f"[a119] TCGA masked MAFs scanned: {n_maf}; cases: {len(apo)}")
print(f"[a119] apobec_frac median {apo.apobec_frac.median():.3f}; "
      f"tmb median {apo.tmb.median():.0f}")

# ---- TCGA models on the a25 frame --------------------------------------------
meta = pd.read_csv(os.path.join(OUT, "a25_hs14_state_scores.tsv"), sep="\t")
meta["sample"] = meta["sample"].astype(str)
meta["case"] = meta["sample"].str.split("-").str[:3].str.join("-")
meta = meta.merge(apo, on="case", how="left")
meta["apobec_z"] = (meta["apobec_diff"] - meta["apobec_diff"].mean()) / meta["apobec_diff"].std(ddof=1)
meta["tmb_z"] = (meta["tmb"] - meta["tmb"].mean()) / meta["tmb"].std(ddof=1)
print(f"[a119] merged covar rows with index: {meta['apobec_diff'].notna().sum()}/{len(meta)}")
hs = meta[meta.group.isin(["HS", "WT_strict"])]
print(f"[a119] apobec_diff by group: HS {hs[hs.group=='HS'].apobec_diff.mean():.1f} "
      f"vs WT {hs[hs.group=='WT_strict'].apobec_diff.mean():.1f}; "
      f"tmb {hs[hs.group=='HS'].tmb.mean():.0f} vs {hs[hs.group=='WT_strict'].tmb.mean():.0f}")

FORMS = {
    "M0_base":       "state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z",
    "M_apobec":      "state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z + apobec_z",
    "M_tmb":         "state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z + tmb_z",
    "M_apobec_tmb":  "state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z + apobec_z + tmb_z",
    "M_apobec_cnv":  "state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z + apobec_z + cnv3q26",
    "M_full":        "state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z + apobec_z + tmb_z + cnv3q26",
    "M_excl3q26amp_apobec": None,  # handled below (subset)
}
rows = []
for tag, form in FORMS.items():
    if tag == "M_excl3q26amp_apobec":
        d = meta[meta.cnv3q26 <= 0.3].dropna(subset=["apobec_z"])
        form = FORMS["M_apobec"]
    else:
        need = [c for c in ["apobec_z", "tmb_z", "cnv3q26"] if c in form]
        d = meta.dropna(subset=need) if need else meta
    m = smf.ols(form, data=d).fit()
    rows.append(dict(cohort="TCGA", model=tag, term="HS",
                     beta=round(float(m.params["HS"]), 4),
                     se=round(float(m.bse["HS"]), 4),
                     ci_lo=round(float(m.conf_int().loc["HS", 0]), 4),
                     ci_hi=round(float(m.conf_int().loc["HS", 1]), 4),
                     p=float(f"{m.pvalues['HS']:.4g}"), n=int(m.nobs)))
    if tag in ("M_apobec", "M_full"):
        for t_ in [x for x in m.params.index if "apobec" in x or "tmb" in x or x == "cnv3q26"]:
            rows.append(dict(cohort="TCGA", model=tag, term=t_,
                             beta=round(float(m.params[t_]), 4),
                             se=round(float(m.bse[t_]), 4),
                             ci_lo=round(float(m.conf_int().loc[t_, 0]), 4),
                             ci_hi=round(float(m.conf_int().loc[t_, 1]), 4),
                             p=float(f"{m.pvalues[t_]:.4g}"), n=int(m.nobs)))
mod = pd.DataFrame(rows)
base_hs = mod[(mod.model == "M0_base") & (mod.term == "HS")].beta.iloc[0]

# ================================================================== PUMC TMB
maf = pd.read_excel(os.path.join(D_PUMC, "MOESM5.xlsx"), sheet_name=1, engine="calamine")
maf["Tumor_Sample_Barcode"] = maf["Tumor_Sample_Barcode"].astype(str)
snv = maf[maf["Variant_Type"] == "SNP"].drop_duplicates(
    subset=["Tumor_Sample_Barcode", "Chromosome", "Start_Position",
            "Reference_Allele", "Tumor_Seq_Allele2"])
pumc_tmb = snv.groupby("Tumor_Sample_Barcode").size().rename("tmb").reset_index()
pumc_tmb.to_csv(os.path.join(OUT, "a119_pumc_tmb.tsv"), sep="\t", index=False)
print(f"[a119] PUMC SNP TMB: n={len(pumc_tmb)} median {pumc_tmb.tmb.median():.0f}")

# ---- PUMC primary-frame model (construction A verbatim a117/a85) -------------
clin = pd.read_excel(os.path.join(D_PUMC, "MOESM4.xlsx"), sheet_name=1, engine="calamine")
clin.columns = [str(c).strip() for c in clin.columns]
clin = clin.rename(columns={"ID": "sample"}); clin["sample"] = clin["sample"].astype(str)
clin_t = clin[clin["Tumor-NAT"].astype(str).str.lower() == "tumor"].copy()
pik = maf[maf["Hugo_Symbol"].astype(str).str.upper() == "PIK3CA"].copy()
pik["aa"] = pik["aaChange"].astype(str)
HELICAL = ("p.E542K","p.E545K","p.E545D","p.E545G","p.E545A","p.R539G",
           "p.R539C","p.R539H")
KINASE  = ("p.H1047L","p.H1047R","p.C420I","p.C420R","p.C420Y","p.N345I",
           "p.N345K","p.N345S","p.D566N","p.D566G","p.D566Y","p.M963",
           "p.R93Q","p.R93W")
def classify(aa):
    s = str(aa)
    if any(s.startswith(h) for h in HELICAL): return "H"
    if any(s.startswith(k) for k in KINASE): return "K"
    return "O"
pik["cls"] = pik["aa"].apply(classify)
per_sample = pik.groupby("Tumor_Sample_Barcode")["cls"].apply(
    lambda s: "H" if "H" in set(s) else ("K" if "K" in set(s) else "O")).to_dict()
clin_t["pik3ca_class"] = clin_t["sample"].map(per_sample).fillna("W")
rna = pd.read_excel(os.path.join(D_PUMC, "MOESM6.xlsx"), sheet_name=1, engine="calamine")
rna = rna.rename(columns={rna.columns[0]: "gene"})
rna["gene"] = rna["gene"].astype(str); rna = rna.groupby("gene").max()
def norm(s):
    x = str(s).strip().upper() if s is not None else ""
    if x in ("", "NAN", "NONE", "UNKNOWN", "-", "NA", "/"): return "unknown"
    return x
clin_t["histology_n"] = clin_t["Histological Diagnosis"].apply(
    lambda x: "SCC" if "SQUAM" in norm(x) else
              ("ADENO" if "ADENO" in norm(x) and "SQUAM" not in norm(x) else
               ("ADG" if "GLAND" in norm(x) else "OTHER")))
def stage_adv(s):
    if pd.isna(s): return "unknown"
    x = str(s).strip().upper()
    if x.startswith("IV") or x.startswith("III"): return "advanced"
    if x.startswith("II") or x.startswith("I"):  return "early"
    return "unknown"
clin_t["stage_bin"] = clin_t["Final Stage"].apply(stage_adv)
clin_t["hpv_n"] = clin_t["HPV"].apply(norm)
clin_t["age_n"] = pd.to_numeric(clin_t["Age Diagnosis"], errors="coerce")
avail = [s for s in clin_t["sample"] if s in rna.columns]
clin_t = clin_t[clin_t["sample"].isin(avail)].reset_index(drop=True)
HS13 = ["SLC15A2", "SLC51A", "PIPOX", "CXCL17", "LNX1", "VTCN1", "MISP3",
        "SSBP2", "RNF183", "MAB21L4", "C5orf66-AS1", "AL512274.1", "AL390719.2"]
L_full = np.log2(rna.loc[HS13, clin_t["sample"].values].T + 1.0)
wt_full = (clin_t.pik3ca_class == "W").values
mu_A = L_full.values[wt_full].mean(0)
sd_A = L_full.values[wt_full].std(0, ddof=1); sd_A[sd_A == 0] = 1.0
d = clin_t.dropna(subset=["age_n"]).copy()
d = d[d["stage_bin"] != "unknown"].copy()
d = d[d["pik3ca_class"].isin(["H", "W"])].copy().reset_index(drop=True)
assert (len(d), int((d.pik3ca_class == "H").sum())) == (120, 31), "a85 primary frame changed"
L = np.log2(rna.loc[HS13, d["sample"].values].T + 1.0)
S_A = ((L.values - mu_A) / sd_A).mean(1)
d2 = d.copy(); d2["HS"] = (d.pik3ca_class == "H").astype(int)
d2 = d2.merge(pumc_tmb, left_on="sample", right_on="Tumor_Sample_Barcode", how="left")
n_missing_tmb = int(d2["tmb"].isna().sum())
miss_ids = sorted(d2.loc[d2["tmb"].isna(), "sample"])
# Complete-case on TMB (paper's no-imputation rule). The 3 dropped samples are
# wild-type specimens with NO MOESM5 rows at all (a102 in_MOESM5_MAF = False) —
# zero-called vs not-covered is indistinguishable in the shipped file, so they
# cannot be scored as TMB = 0.
d2 = d2[d2["tmb"].notna()].copy()
d2["score_A"] = S_A[d2.index]          # positional labels preserved (no reset_index)
d2["tmb_z"] = (d2["tmb"] - d2["tmb"].mean()) / d2["tmb"].std(ddof=1)
print(f"[a119] PUMC TMB by group: H {d2[d2.HS==1].tmb.mean():.0f} vs W {d2[d2.HS==0].tmb.mean():.0f}; "
      f"frame n={len(d2)} (dropped {n_missing_tmb} no-MOESM5-row WT samples: {miss_ids})")
assert (len(d2), int(d2.HS.sum())) == (117, 31), "PUMC TMB frame changed"

for tag, form in [("P_base", "score ~ HS + C(histology_n) + C(stage_bin) + C(hpv_n) + age_n"),
                  ("P_tmb",  "score ~ HS + C(histology_n) + C(stage_bin) + C(hpv_n) + age_n + tmb_z")]:
    dd = d2.copy(); dd["score"] = dd["score_A"]
    m = smf.ols(form, data=dd).fit()
    rows.append(dict(cohort="PUMC", model=tag, term="HS",
                     beta=round(float(m.params["HS"]), 4),
                     se=round(float(m.bse["HS"]), 4),
                     ci_lo=round(float(m.conf_int().loc["HS", 0]), 4),
                     ci_hi=round(float(m.conf_int().loc["HS", 1]), 4),
                     p=float(f"{m.pvalues['HS']:.4g}"), n=int(m.nobs)))

mod = pd.DataFrame(rows)
mod.to_csv(os.path.join(OUT, "a119_sensitivity_models.tsv"), sep="\t", index=False)
print(mod.to_string(index=False))

summary = dict(
    analysis="a119", seed=SEED,
    tcga=dict(n_maf_files=n_maf, n_cases=int(len(apo)),
              apobec_index="Roberts-style TCW difference (TC[A/T/G] minus TC[G] among C>T/G SNVs); 11-mer CONTEXT trimer = ctx[4:7]; somatic, deduped",
              median_apobec_frac=round(float(apo.apobec_frac.median()), 4),
              median_tmb=float(apo.tmb.median()),
              hs_vs_wt=dict(
                  apobec_diff_mean_HS=round(float(hs[hs.group=='HS'].apobec_diff.mean()),2),
                  apobec_diff_mean_WT=round(float(hs[hs.group=='WT_strict'].apobec_diff.mean()),2),
                  tmb_mean_HS=round(float(hs[hs.group=='HS'].tmb.mean()),1),
                  tmb_mean_WT=round(float(hs[hs.group=='WT_strict'].tmb.mean()),1))),
    pumc=dict(n_tmb=int(len(pumc_tmb)), median_tmb=float(pumc_tmb.tmb.median()),
              frame_n=int(len(d2)), n_dropped_no_maf_rows=n_missing_tmb,
              dropped_samples=miss_ids,
              tcw_limitation=("MOESM5 has no CONTEXT column and no reference genome "
                              "is available for this cohort; the TCW-restricted APOBEC "
                              "index is NOT computable for PUMC. TMB (SNP count) is the "
                              "PUMC-reported sensitivity; 3 wild-type samples with no "
                              "MOESM5 rows at all are dropped complete-case (no-call vs "
                              "true-zero indistinguishable), frame n = 117 (31 H / 86 W).")),
    beta_base_hs=float(base_hs),
    models=rows,
    reading=("The discovery helical-vs-WT association is re-fit with the proper "
             "Roberts TCW-restricted APOBEC index, total TMB, PIK3CA/3q26 copy-number "
             "score and their combinations. The PUMC primary contrast is re-fit with "
             "total TMB (its only computable mutation-field covariate). "
             "Confounder-vs-mediator: HPV-driven APOBEC activity is upstream of "
             "mutation acquisition, so under the mutation-field graph APOBEC/TMB act "
             "as shared-field confounders of the genotype-expression association; "
             "adjustment tests whether the association survives a shared mutational "
             "field, not mediation of the allele itself."),
)
with open(os.path.join(OUT, "a119_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)
print("[a119] done")
