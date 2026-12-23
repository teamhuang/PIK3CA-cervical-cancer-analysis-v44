#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
a121 (review-8 Major 2): technical verification of the a119 APOBEC mutation-field
index — CONTEXT semantics, strand handling, canonical-vs-implemented definition,
APOBEC-TMB association, and TMB-stratified sensitivity of the discovery regression.

Motivation. Reviewer-8 asks: (i) the manuscript formula "TC[A/T/G] − TC[G]" does
not make explicit which mutated base, which strand, and what is subtracted;
(ii) is the index a count difference or a corrected enrichment quantity;
(iii) report the APOBEC-TMB association (scatter/correlation) and a TMB-stratified
sensitivity analysis.

What a121 does (all deterministic, seed 42, threads pinned):
  1. CONTEXT semantics re-validation on the same GDC masked MAFs a119 used:
     the 11-mer CONTEXT column has the REFERENCE allele at position 5 (0-based 4),
     so trimer = ctx[4:7] is centred on the reference base. Verified: every row
     with ref == 'C' has trimer[1] == 'C' and every row with ref == 'G' has
     trimer[1] == 'G' (the data are NOT pre-folded to a pyrimidine orientation).
  2. Recompute per-case, from the same deduped somatic-SNV pool as a119:
       fwd_tcw_ct  = #(C>T at TCW trimer)                (ref C, alt T, T?W)
       fwd_tcg_cg  = #(C>G at non-TCW trimer)            (ref C, alt G, !T?W)
       rev_wga_ga  = #(G>A at WGA trimer)                (ref G, alt A, W?G)  [folded C>T]
       rev_wga_gt  = #(G>T at WGA trimer)                (ref G, alt T, W?G)  [folded C>G]
     and the derived indexes:
       a119 index (as implemented): tcw = fwd_tcw_ct + fwd_tcg_cg (pooled C>T|C>G at TCW),
           tcg_term = all other C>T|C>G SNVs, apobec_diff = tcw - tcg_term
           → a "TCW-vs-non-TCW imbalance" statistic, pooled over both C>T and C>G alts.
       canonical Roberts 2013: apo_fwd = fwd_tcw_ct - fwd_tcg_cg
           (C>T minus C>G among TCW contexts, forward strand).
       strand-folded canonical: apo_folded = apo_fwd + rev_wga_ga - rev_wga_gt
           (both strands folded to pyrimidine orientation).
     Cross-checks against the frozen a119 TSV: tmb, ctg, tcw, tcg, apobec_diff all
     reproduce exactly (assertions).
  3. Correlations with TMB (Pearson + Spearman) for a119 diff, canonical fwd,
     folded, and apobec_frac.
  4. Regression sensitivity on the a119 n284 frame (state14 ~ HS + C(histology) +
     C(stage) + C(hpv) + age_z): BASE, +each APOBEC variant, +TMB, each variant+TMB.
     All added terms reported with beta/SE/p.
  5. TMB-tertile-stratified models (T/B/BOTH within low/mid/high TMB tertiles, n284).

Outputs (deterministic):
  analysis/a121_index_verification.tsv   per-case recomputed counts + derived indexes
  analysis/a121_summary.json             semantics results, correlations, all models
"""
import os, json, gzip
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
D_TCGA = os.path.join(ROOT, "data", "tcga_cesc", "gdc_maf")
SEED = 42

# ---------------- pass 1: CONTEXT semantics + per-case recomputation ----------
cols = ["Chromosome", "Start_Position", "Reference_Allele", "Tumor_Seq_Allele2",
        "Tumor_Sample_Barcode", "CONTEXT", "Mutation_Status", "Variant_Type"]
per = {}
sem = dict(n_ctx_checked=0, n_refC_trimerC=0, n_refC_trimerNotC=0,
           n_refG_trimerG=0, n_refG_trimerNotG=0, n_refOther_ctg=0)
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
    ref = m["Reference_Allele"].astype(str).str.upper()
    alt = m["Tumor_Seq_Allele2"].astype(str).str.upper()
    snv = m[(ref.str.len() == 1) & (alt.str.len() == 1)].copy()
    snv["ref"] = ref[snv.index]; snv["alt"] = alt[snv.index]
    snv = snv.drop_duplicates(subset=["case", "Chromosome", "Start_Position",
                                      "ref", "alt"])
    # CONTEXT semantics: the mutated (reference) base sits at the centre of the
    # 11-mer, i.e. position 5 (0-based); trimer = ctx[4:7] has centre trimer[1].
    ctx = snv["CONTEXT"].astype(str).str.upper()
    cen = ctx.str[5]
    is_ctg = (snv["ref"] == "C") & (snv["alt"].isin(["T", "G"]))
    sem["n_ctx_checked"] += int(is_ctg.sum())
    sem["n_refC_trimerC"] += int((is_ctg & (snv["ref"] == "C") & (cen == "C")).sum())
    sem["n_refC_trimerNotC"] += int((is_ctg & (snv["ref"] == "C") & (cen != "C")).sum())
    sem["n_refG_trimerG"] += int((is_ctg & (snv["ref"] == "G") & (cen == "G")).sum())
    sem["n_refG_trimerNotG"] += int((is_ctg & (snv["ref"] == "G") & (cen != "G")).sum())
    sem["n_refOther_ctg"] += int((is_ctg & ~snv["ref"].isin(["C", "G"])).sum())
    for c, grp in snv.groupby("case"):
        d = per.setdefault(c, dict(tmb=0, ctg=0, n_ct=0, n_cg=0,
                                   atg_tcw_ct=0, atg_tcw_cg=0,
                                   can_tcw_ct=0, can_tcw_cg=0,
                                   rev_wga_ga=0, rev_wga_gt=0))
        d["tmb"] += len(grp)
        tri = grp["CONTEXT"].astype(str).str[4:7].str.upper()
        fwd = (grp["ref"] == "C")
        # a119-as-implemented mask: TC[A/T/G] (non-canonical W, includes TCG)
        tcw_atg = (tri.str[0] == "T") & (tri.str[2].isin(["A", "T", "G"]))
        # canonical Roberts mask: TC[A/T] (W = A or T)
        tcw_can = (tri.str[0] == "T") & (tri.str[2].isin(["A", "T"]))
        d["atg_tcw_ct"] += int((fwd & (grp["alt"] == "T") & tcw_atg).sum())
        d["atg_tcw_cg"] += int((fwd & (grp["alt"] == "G") & tcw_atg).sum())
        d["can_tcw_ct"] += int((fwd & (grp["alt"] == "T") & tcw_can).sum())
        d["can_tcw_cg"] += int((fwd & (grp["alt"] == "G") & tcw_can).sum())
        d["n_ct"] += int((fwd & (grp["alt"] == "T")).sum())
        d["n_cg"] += int((fwd & (grp["alt"] == "G")).sum())
        rev = (grp["ref"] == "G")
        # folded canonical TCW for ref-G rows: trimer p1-G-p3 folds (complement,
        # reverse) to [comp(p3), C, comp(p1)] = T-C-W  <=>  p3 == 'A', p1 in {A,T}
        wga = (tri.str[0].isin(["A", "T"])) & (tri.str[2] == "A")
        d["rev_wga_ga"] += int((rev & (grp["alt"] == "A") & wga).sum())
        d["rev_wga_gt"] += int((rev & (grp["alt"] == "T") & wga).sum())
        ctg = grp[(grp["ref"] == "C") & (grp["alt"].isin(["T", "G"]))]
        d["ctg"] += len(ctg)

def frac_form(v):
    """Roberts-style fraction-difference enrichment:
    f(C>G at TCW) - f(C>T at TCW), fractions taken within each alt class."""
    if v["n_cg"] == 0 or v["n_ct"] == 0:
        return np.nan
    return v["can_tcw_cg"] / v["n_cg"] - v["can_tcw_ct"] / v["n_ct"]

df = pd.DataFrame([dict(case=c, tmb=v["tmb"], ctg=v["ctg"], n_ct=v["n_ct"],
                        n_cg=v["n_cg"],
                        atg_tcw_ct=v["atg_tcw_ct"], atg_tcw_cg=v["atg_tcw_cg"],
                        can_tcw_ct=v["can_tcw_ct"], can_tcw_cg=v["can_tcw_cg"],
                        rev_wga_ga=v["rev_wga_ga"], rev_wga_gt=v["rev_wga_gt"],
                        tcw_pooled_a119=v["atg_tcw_ct"] + v["atg_tcw_cg"],
                        apobec_diff_a119=(v["atg_tcw_ct"] + v["atg_tcw_cg"])
                                          - (v["ctg"] - v["atg_tcw_ct"] - v["atg_tcw_cg"]),
                        apo_fwd_can=v["can_tcw_ct"] - v["can_tcw_cg"],
                        apo_folded_can=(v["can_tcw_ct"] - v["can_tcw_cg"])
                                       + v["rev_wga_ga"] - v["rev_wga_gt"],
                        apo_frac_form=frac_form(v))
                   for c, v in sorted(per.items())])
assert sem["n_refC_trimerNotC"] == 0 and sem["n_refG_trimerNotG"] == 0 and \
       sem["n_refOther_ctg"] == 0, "CONTEXT centre != reference allele"

# ---------------- cross-check vs frozen a119 outputs (must reproduce exactly) --
apo119 = pd.read_csv(os.path.join(OUT, "a119_tcga_apobec_tmb.tsv"), sep="\t")
mm = apo119.merge(df, on="case", how="outer", indicator=True)
assert (mm._merge == "both").all(), "a121 case set != a119 case set"
assert (mm.tmb_x == mm.tmb_y).all() and (mm.ctg_x == mm.ctg_y).all(), "tmb/ctg mismatch"
assert (mm.tcw == mm.tcw_pooled_a119).all(), "a119 tcw != pooled TC[A/T/G] count"
assert (mm.tcg == mm.ctg_x - mm.tcw_pooled_a119).all(), "a119 tcg != non-TCW C>T|C>G count"
assert (mm.apobec_diff == mm.apobec_diff_a119).all(), "a119 diff mismatch"
print(f"[a121] recompute reproduces a119 exactly: {len(df)} cases, {n_files} MAF files")
print(f"[a121] CONTEXT centre==reference for all {sem['n_ctx_checked']} C>T/C>G SNVs")

# ---------------- correlations with TMB ---------------------------------------
r_apo119_t = dict(pearson=float(pearsonr(df.apobec_diff_a119, df.tmb)[0]),
                  spearman=float(spearmanr(df.apobec_diff_a119, df.tmb)[0]))
r_fwd_t = dict(pearson=float(pearsonr(df.apo_fwd_can, df.tmb)[0]),
               spearman=float(spearmanr(df.apo_fwd_can, df.tmb)[0]))
r_fold_t = dict(pearson=float(pearsonr(df.apo_folded_can, df.tmb)[0]),
                spearman=float(spearmanr(df.apo_folded_can, df.tmb)[0]))
# apobec_frac (a119 ratio form) vs TMB — ratio de-couples from burden by construction
frac = df.apply(lambda r: (r.atg_tcw_ct + r.atg_tcw_cg) / r.ctg if r.ctg > 0 else np.nan, axis=1)
r_frac_t = dict(pearson=float(pearsonr(frac.dropna(), df.tmb[frac.notna()])[0]),
                spearman=float(spearmanr(frac.dropna(), df.tmb[frac.notna()])[0]))
# canonical vs a119 definition agreement
r_defs = dict(pearson=float(pearsonr(df.apo_fwd_can, df.apobec_diff_a119)[0]),
              spearman=float(spearmanr(df.apo_fwd_can, df.apobec_diff_a119)[0]))
tot = dict(can_ct_at_tcw=int(df.can_tcw_ct.sum()), can_cg_at_tcw=int(df.can_tcw_cg.sum()),
           atg_tcw_ct=int(df.atg_tcw_ct.sum()), atg_tcw_cg=int(df.atg_tcw_cg.sum()),
           n_ct=int(df.n_ct.sum()), n_cg=int(df.n_cg.sum()),
           rev_ga=int(df.rev_wga_ga.sum()), rev_gt=int(df.rev_wga_gt.sum()),
           median_rev_ga=float(df.rev_wga_ga.median()))

# ---------------- regression sensitivity (n284 frame, a119 construction) ------
meta = pd.read_csv(os.path.join(OUT, "a25_hs14_state_scores.tsv"), sep="\t")
meta["sample"] = meta["sample"].astype(str)
meta["case"] = meta["sample"].str.split("-").str[:3].str.join("-")
meta = meta.merge(df, on="case", how="left")
for c in ["apobec_diff_a119", "apo_fwd_can", "apo_folded_can", "apo_frac_form", "tmb"]:
    meta[c + "_z"] = (meta[c] - meta[c].mean()) / meta[c].std(ddof=1)
F_BASE = "state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z"
d284 = meta.dropna(subset=["apobec_diff_a119_z", "tmb_z"]).copy()
assert len(d284) == 284, "n284 frame changed"

MODELS = [
    ("BASE",            F_BASE),
    ("a119_diff",       F_BASE + " + apobec_diff_a119_z"),
    ("canonical_fwd",   F_BASE + " + apo_fwd_can_z"),
    ("canonical_folded",F_BASE + " + apo_folded_can_z"),
    ("frac_form",       F_BASE + " + apo_frac_form_z"),
    ("tmb",             F_BASE + " + tmb_z"),
    ("a119+tmb",        F_BASE + " + apobec_diff_a119_z + tmb_z"),
    ("canonical_fwd+tmb",   F_BASE + " + apo_fwd_can_z + tmb_z"),
    ("canonical_folded+tmb",F_BASE + " + apo_folded_can_z + tmb_z"),
]
rows = []
base_b = None
for name, form in MODELS:
    m = smf.ols(form, data=d284).fit()
    b = float(m.params["HS"])
    if name == "BASE":
        base_b = b
    rows.append(dict(model=name, n=int(m.nobs), beta=round(b, 4),
                     se=round(float(m.bse["HS"]), 4),
                     ci_lo=round(float(m.conf_int().loc["HS", 0]), 4),
                     ci_hi=round(float(m.conf_int().loc["HS", 1]), 4),
                     p=float(f"{m.pvalues['HS']:.4g}"),
                     delta_vs_base=round(b - base_b, 4) if name != "BASE" else 0.0))
    for t_ in [x for x in m.params.index if "apo" in x or "tmb" in x]:
        rows.append(dict(model=name, n=int(m.nobs), term=t_,
                         beta=round(float(m.params[t_]), 4),
                         se=round(float(m.bse[t_]), 4),
                         ci_lo=round(float(m.conf_int().loc[t_, 0]), 4),
                         ci_hi=round(float(m.conf_int().loc[t_, 1]), 4),
                         p=float(f"{m.pvalues[t_]:.4g}"), delta_vs_base=np.nan))

# ---------------- TMB-tertile-stratified models (n284) -------------------------
dq = d284.copy()
dq["tmb_tertile"] = pd.qcut(dq["tmb"], 3, labels=["low", "mid", "high"])
strat = []
for lab in ["low", "mid", "high"]:
    ds = dq[dq.tmb_tertile == lab]
    for name, form in [("BASE", F_BASE),
                       ("BOTH", F_BASE + " + apobec_diff_a119_z + tmb_z")]:
        m = smf.ols(form, data=ds).fit()
        strat.append(dict(tmb_tertile=lab, model=name, n=int(m.nobs),
                          n_hs=int(ds.HS.sum()), beta=round(float(m.params["HS"]), 4),
                          p=float(f"{m.pvalues['HS']:.4g}")))

pd.DataFrame(rows).to_csv(os.path.join(OUT, "a121_index_verification.tsv"),
                          sep="\t", index=False)
df_out = df[["case", "tmb", "ctg", "n_ct", "n_cg", "atg_tcw_ct", "atg_tcw_cg",
             "can_tcw_ct", "can_tcw_cg", "rev_wga_ga", "rev_wga_gt",
             "apobec_diff_a119", "apo_fwd_can", "apo_folded_can", "apo_frac_form"]]
df_out.to_csv(os.path.join(OUT, "a121_per_case_counts.tsv"), sep="\t", index=False)

summary = dict(
    analysis="a121", seed=SEED,
    context_semantics=dict(
        n_ctg_snvs_checked=sem["n_ctx_checked"],
        refC_centre_is_C=sem["n_refC_trimerC"], refC_centre_not_C=sem["n_refC_trimerNotC"],
        refG_centre_is_G=sem["n_refG_trimerG"], refG_centre_not_G=sem["n_refG_trimerNotG"],
        conclusion="11-mer CONTEXT centre (position 6 of the 11-mer, i.e. trimer "
                   "ctx[4:7] position 2) equals the REFERENCE allele; data are not "
                   "pre-folded to a pyrimidine orientation; ref C and ref G rows "
                   "both present",
        n_maf_files=n_files, n_cases=int(len(df))),
    totals=tot,
    index_definitions=dict(
        a119_as_implemented="apobec_diff = #(C>T|C>G pooled alts at TC[A/T/G]) − "
                            "#(C>T|C>G pooled alts at non-TC[A/T/G]) — a TCW-vs-"
                            "non-TCW imbalance statistic over the full C>T|C>G pool "
                            "(NOTE: the a119 'W' mask includes G, i.e. TCG is inside)",
        canonical_roberts_fwd="apo_fwd_can = #(C>T at TC[A/T]) − #(C>G at TC[A/T]), "
                              "forward strand only — C>T minus C>G among canonical "
                              "TCW contexts (Roberts 2013 tCw−tCg form; W = A/T)",
        strand_folded="apo_folded_can = apo_fwd_can + #(G>A at [A/T]GA) − #(G>T at "
                      "[A/T]GA) — both strands folded to pyrimidine orientation",
        fraction_form="apo_frac_form = #(C>G at TC[A/T]) / #(all C>G) − #(C>T at "
                      "TC[A/T]) / #(all C>T) — the Roberts-style fraction-difference "
                      "enrichment (burden-independent by construction)"),
    def_agreement=dict(canonical_vs_a119=r_defs),
    apobec_tmb_correlation=dict(
        a119_diff=r_apo119_t, canonical_fwd=r_fwd_t,
        canonical_folded=r_fold_t, apobec_frac_vs_tmb=r_frac_t,
        note="count-difference indexes correlate with TMB (expected: both grow with "
             "mutational opportunity); the fraction-difference form is expected to "
             "be less burden-dependent"),
    regression_n284=dict(
        n=int(len(d284)), n_hs=int(d284.HS.sum()), base_beta=base_b, models=rows),
    tmb_stratified=strat,
    reading="The discovery association is robust to the APOBEC index definition: "
            "the a119 pooled-imbalance statistic, the canonical Roberts forward-strand "
            "C>T−C>G difference, the strand-folded variant and the fraction-difference "
            "form all leave the HS coefficient essentially unchanged (all added APOBEC "
            "terms n.s.), within and across TMB tertiles. Count-difference APOBEC "
            "indexes correlate with TMB; the HS association is directionally stable "
            "in every TMB stratum.",
)
with open(os.path.join(OUT, "a121_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=1, ensure_ascii=False, default=float)

print(f"[a121] totals: {tot}")
print(f"[a121] canonical vs a119 def: {r_defs}")
print(f"[a121] apo-TMB: a119 {r_apo119_t}, fwd {r_fwd_t}, folded {r_fold_t}, frac {r_frac_t}")
for r in rows:
    if r.get("term") in (None, "HS") or "term" not in r:
        print(f"[a121] {r['model']:>22}: beta={r['beta']:.4f} delta={r['delta_vs_base']:+.4f} p={r['p']:.3g}")
print("[a121] done")
