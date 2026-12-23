#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analysis 25 (Gate v4 / 方案3 第三节): freeze HS14 v1.1 and re-run N1.
HS14 v1.1 = 15-gene TCGA-HS-state v1 minus SOX2 (SOX2 is the only gene also
elevated in other-PIK3CA, and sits next to PIK3CA in the 3q26 amplicon).
SOX2 is reclassified as a supportive differentiation marker.

Models: identical to a21 (M0/M1/M2/M3/M4/M5/M6 + per-gene G1/G2/G5/G6)
with two endpoints: state14 (v1.1) and state15 (v1, for direct comparison).

Outputs: analysis/TCGA-HS-state_v1.1_HS14.tsv
         analysis/a25_hs14_sensitivity_results.tsv
         analysis/a25_hs14_state_scores.tsv
"""
import os
import re
import numpy as np
import pandas as pd
import openpyxl
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
STATE15 = os.path.join(OUT, "TCGA-HS-state_v1.tsv")
SC15 = os.path.join(OUT, "a21_n1_state_scores.tsv")   # covars + gene L2CPM
RESULTS = os.path.join(OUT, "a21_n1_sensitivity_results.tsv")


def term_table(model, tag, endpoint, n):
    return [{"model": tag, "endpoint": endpoint, "term": name,
             "beta": float(model.params[name]), "se": float(model.bse[name]),
             "p": float(model.pvalues[name]), "n": int(n)}
            for name in model.params.index]


def main():
    sig15 = pd.read_csv(STATE15, sep="\t")
    gcol = "gene" if "gene" in sig15.columns else ("symbol" if "symbol" in
                                                   sig15.columns else
                                                   sig15.columns[0])
    sig15 = sig15[gcol].astype(str).tolist()
    sig14 = [g for g in sig15 if g != "SOX2"]
    pd.DataFrame({"gene": sig14}).to_csv(
        os.path.join(OUT, "TCGA-HS-state_v1.1_HS14.tsv"), sep="\t", index=False)
    print("HS14 v1.1 frozen:", sig14)

    meta = pd.read_csv(SC15, sep="\t")
    Z = meta[[f"g_{g}" for g in sig14]]
    meta["state14"] = Z.mean(axis=1).values
    meta.to_csv(os.path.join(OUT, "a25_hs14_state_scores.tsv"), sep="\t",
                index=False)

    BASE15 = "state_score ~ HS + C(histology) + C(stage) + C(hpv) + age_z"
    M1_15 = BASE15 + " + cnv3q26"
    BASE14 = "state14 ~ HS + C(histology) + C(stage) + C(hpv) + age_z"
    M1_14 = BASE14 + " + cnv3q26"

    results = []

    def fit(tag, form, df, endpoint):
        d = df.dropna(subset=["cnv3q26"]) if "cnv3q26" in form else df
        m = smf.ols(form, data=d).fit()
        results.extend(term_table(m, tag, endpoint, len(d)))

    # paired models: each v1 model re-run with v1.1 endpoint
    fit("M0_base", BASE14, meta, "state14")
    fit("M1_3q26", M1_14, meta, "state14")
    fit("M4_burden", M1_14 + " + burden_z", meta, "state14")
    fit("M2_SCC_only", M1_14, meta[meta.histology == "SCC"], "state14")
    fit("M3_excl_3q26amp", BASE14, meta[meta.cnv3q26 <= 0.3], "state14")
    hs_wt = meta[meta.group.isin(["HS", "WT_strict"])]
    fit("M5_alleles", M1_14.replace("HS +", "E545K + E542K +", 1), hs_wt,
        "state14")
    fit("M6_vs_otherPIK3CA", M1_14.replace("HS +", "HS + otherPIK3CA +", 1),
        meta, "state14")

    # per-gene G1 (strict model) for the 14 genes
    for gene in sig14:
        col = f"g_{gene}"
        sub = meta.rename(columns={col: "y"})
        d = sub.dropna(subset=["cnv3q26"])
        m = smf.ols(M1_14.replace("state14", "y"), data=d).fit()
        results.extend(term_table(m, "G1_3q26", col, len(d)))

    res = pd.DataFrame(results)
    res.to_csv(os.path.join(OUT, "a25_hs14_sensitivity_results.tsv"), sep="\t",
               index=False)

    # ---- comparison table HS15 vs HS14
    old = pd.read_csv(RESULTS, sep="\t")
    rows = []
    for model, form_note in [("M0_base", "base"), ("M1_3q26", "+3q26"),
                             ("M2_SCC_only", "SCC only"),
                             ("M3_excl_3q26amp", "excl 3q26 amp"),
                             ("M4_burden", "+burden"),
                             ("M5_alleles", "E545K/E542K"),
                             ("M6_vs_otherPIK3CA", "vs other-PIK3CA")]:
        for term in ["HS", "E545K", "E542K", "otherPIK3CA"]:
            b15 = old[(old.model == model) & (old.endpoint == "state_score") &
                      (old.term == term)]
            b14 = res[(res.model == model) & (res.endpoint == "state14") &
                      (res.term == term)]
            if len(b15) and len(b14):
                rows.append({"model": model, "term": term,
                             "beta_v1_HS15": b15.beta.iloc[0],
                             "p_v1_HS15": b15.p.iloc[0],
                             "beta_v1.1_HS14": b14.beta.iloc[0],
                             "p_v1.1_HS14": b14.p.iloc[0]})
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(OUT, "a25_hs15_vs_hs14_comparison.tsv"), sep="\t",
                index=False)
    print("\n== HS15 (v1) vs HS14 (v1.1) ==")
    print(comp.to_string(index=False))

    g14 = res[res.model == "G1_3q26"]
    print("\n== HS14 per-gene beta (G1 strict model) ==")
    print(g14[["endpoint", "term", "beta", "p"]].to_string(index=False))


if __name__ == "__main__":
    main()
