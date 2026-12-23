#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analysis 21 (Gate v3 / N1): strict deconfounded G2 sensitivity analyses in TCGA.

Endpoints:
  A. state_score: sample-level HS-state v1 score (mean of z-scored log2CPM
     of the 15 frozen TCGA-HS-state v1 genes)
  B. per-gene log2CPM for the 15 genes

Models (statsmodels OLS):
  M0 base    : state ~ HS + histology + stage + HPV + age_z
  M1 +3q26   : M0 + cnv3q26 (continuous)              <- primary strict model
  M4 +burden : M1 + log1p C>T/G burden z
  M2 SCC-only: M1 restricted to squamous carcinoma
  M3 excl-amp: M0 on samples with cnv3q26 <= 0.3
  M5 alleles : E545K + E542K (vs WT) with M1 covars   direction check
  M6 vs-other: HS + otherPIK3CA (vs WT) with M1 covars specificity check

Outputs: analysis/a21_n1_sensitivity_results.tsv
         analysis/a21_n1_state_scores.tsv
"""
import os
import re
import numpy as np
import pandas as pd
import openpyxl
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
COUNTS = os.path.join(OUT, "tcga_cesc_rna_counts.tsv")
SAMPLEMAP = os.path.join(OUT, "tcga_cesc_rna_samplemap.tsv")
GROUPS = os.path.join(OUT, "genotype_groups_3cohorts.tsv")
STATE = os.path.join(OUT, "TCGA-HS-state_v1.tsv")
COV = os.path.join(OUT, "tcga_3q26_apobec_covariates.tsv")
CLIN = os.path.join(ROOT, "data", "tcga_cesc", "gdc_clinical_cesc.tsv")
HPV_XLSX = os.path.join(ROOT, "data", "tcga_cesc",
                        "HPV_status_TCGA-CESC_ppat1008468_s009.xlsx")


def patient_of_sample(s):
    return "-".join(str(s).split("-")[:3])


def hpv_stratum(h):
    h = (str(h) or "").upper()
    if h.startswith("HPV16"):
        return "HPV16"
    if h.startswith("HPV18") or h.startswith("HPV45"):
        return "HPV18_45"
    if h.startswith("HPV"):
        return "other_hr"
    if "NEG" in h:
        return "HPV_neg"
    return "unknown"


def load_hpv():
    wb = openpyxl.load_workbook(HPV_XLSX, read_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    hdr = rows[0]
    i_s, i_h = hdr.index("Sample"), hdr.index("HPV status")
    pat = {}
    for r in rows[1:]:
        if not r[i_s]:
            continue
        pat[patient_of_sample(str(r[i_s]).strip())] = str(r[i_h] or "")
    return pat


def load_clin():
    out = {}
    for r in pd.read_csv(CLIN, sep="\t", dtype=str).to_dict("records"):
        case = r.get("submitter_id", "")
        if not case:
            continue
        try:
            age = float(r.get("demographic.age_at_index", ""))
        except (TypeError, ValueError):
            age = np.nan
        dx = (r.get("diagnoses.0.primary_diagnosis", "") or "").lower()
        if "adenosquamous" in dx:
            hist = "ADSC"
        elif "squamous" in dx:
            hist = "SCC"
        elif "adenocarcin" in dx:
            hist = "ADC"
        else:
            hist = "OTHER"
        stage = str(r.get("diagnoses.0.ajcc_pathologic_stage", "") or "") + \
                str(r.get("diagnoses.0.figo_stage", "") or "")
        m = re.search(r"(?:stage\s*)?([IV]+)", stage, re.I) if stage else None
        rom = m.group(1).upper() if m else ""
        if rom.startswith(("III", "IV")):
            stg = "advanced"
        elif rom:
            stg = "early"
        else:
            stg = "unknown"
        out[case] = (age, hist, stg)
    return out


def term_table(model, tag, endpoint, n):
    return [{"model": tag, "endpoint": endpoint, "term": name,
             "beta": float(model.params[name]), "se": float(model.bse[name]),
             "p": float(model.pvalues[name]), "n": int(n)}
            for name in model.params.index]


def main():
    g = pd.read_csv(GROUPS, sep="\t")
    g = g[g.cohort == "cesc_tcga_gdc"].copy()
    grp_map, allele_map = {}, {}
    for r in g.itertuples():
        grp_map[r.patientId] = r.PIK3CA_group
        pc = str(r.protein_changes)
        if r.PIK3CA_group == "HS":
            if "E545K" in pc:
                allele_map[r.patientId] = "E545K"
            elif "E542K" in pc:
                allele_map[r.patientId] = "E542K"

    hpv = {p: hpv_stratum(h) for p, h in load_hpv().items()}
    clin = load_clin()
    cov = pd.read_csv(COV, sep="\t")
    cov_map = {r.case: (r.cnv3q26_score, r.ctg_burden) for r in cov.itertuples()}

    genes = pd.read_csv(STATE, sep="\t")
    gcol = "gene" if "gene" in genes.columns else ("symbol" if "symbol" in
                                                   genes.columns else
                                                   genes.columns[0])
    sig = genes[gcol].astype(str).tolist()
    print(f"frozen signature ({len(sig)}):", sig)

    samples = pd.read_csv(SAMPLEMAP, sep="\t")["sample"].astype(str).tolist()
    by_pat = {}
    for s in samples:
        by_pat.setdefault(patient_of_sample(s), []).append(s)

    keep_samples, meta = [], []
    for p, ss in by_pat.items():
        gname = grp_map.get(p)
        if gname not in ("HS", "WT_strict", "OTHER", "KD", "AMP"):
            continue
        prim = [s for s in ss if s.split("-")[3:4] == ["01"]] or ss
        s = prim[0]
        keep_samples.append(s)
        age, hist, stg = clin.get(p, (np.nan, "OTHER", "unknown"))
        q26, ctg = cov_map.get(p, (np.nan, np.nan))
        meta.append({"sample": s, "patient": p, "group": gname,
                     "allele": allele_map.get(p, ""),
                     "age": age, "histology": hist, "stage": stg,
                     "hpv": hpv.get(p, "unknown"),
                     "cnv3q26": q26, "ctg_burden": ctg})
    meta = pd.DataFrame(meta)
    n = len(meta)
    print(f"analysis samples: {n} (HS={int(sum(meta.group=='HS'))}, "
          f"WT={int(sum(meta.group=='WT_strict'))}, "
          f"other={int(sum(meta.group.isin(['OTHER','KD','AMP'])))})")

    colidx = {}
    rows_genes = {}
    tot = np.zeros(n)
    with open(COUNTS, encoding="utf-8") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        colidx = {c: i for i, c in enumerate(hdr)}
        for line in f:
            parts = line.rstrip("\n").split("\t")
            gene = parts[0]
            vals = np.empty(n)
            ok = False
            for j, s in enumerate(keep_samples):
                i = colidx.get(s, -1)
                v = parts[i] if 0 <= i < len(parts) else "NA"
                if v in ("NA", "", "NaN"):
                    vals[j] = 0.0
                else:
                    vals[j] = float(v)
                    ok = True
            if ok:
                tot += vals
            if gene in set(sig):
                rows_genes[gene] = vals
    print(f"signature genes found in matrix: {len(rows_genes)}/{len(sig)}")

    L2 = {k: np.log2(v / tot * 1e6 + 1) for k, v in rows_genes.items()}
    Z = pd.DataFrame({k: (v - v.mean()) / (v.std() if v.std() > 0 else 1.0)
                      for k, v in L2.items()})
    meta["state_score"] = Z.mean(axis=1).values
    for k, v in L2.items():
        meta[f"g_{k}"] = v
    lb = np.log1p(meta.ctg_burden.fillna(0.0))
    meta["burden_z"] = ((lb - lb.mean()) / (lb.std() if lb.std() > 0 else 1.0)
                        ).fillna(0.0)
    meta["age_z"] = ((meta.age - meta.age.mean()) /
                     (meta.age.std() if meta.age.std() > 0 else 1.0)
                     ).fillna(0.0)
    meta["HS"] = (meta.group == "HS").astype(int)
    meta["otherPIK3CA"] = meta.group.isin(["OTHER", "KD", "AMP"]).astype(int)
    meta["E545K"] = (meta.allele == "E545K").astype(int)
    meta["E542K"] = (meta.allele == "E542K").astype(int)
    meta.to_csv(os.path.join(OUT, "a21_n1_state_scores.tsv"), sep="\t",
                index=False)

    BASE = "state_score ~ HS + C(histology) + C(stage) + C(hpv) + age_z"
    M1 = BASE + " + cnv3q26"
    results = []

    def fit_and_record(tag, formula, df, endpoint="state_score"):
        d = df.dropna(subset=["cnv3q26"]) if "cnv3q26" in formula else df
        m = smf.ols(formula, data=d).fit()
        results.extend(term_table(m, tag, endpoint, len(d)))
        return m

    # state_score models
    fit_and_record("M0_base", BASE, meta)
    fit_and_record("M1_3q26", M1, meta)
    fit_and_record("M4_burden", M1 + " + burden_z", meta)
    scc = meta[meta.histology == "SCC"]
    fit_and_record("M2_SCC_only", M1, scc)
    noamp = meta[meta.cnv3q26 <= 0.3]
    fit_and_record("M3_excl_3q26amp", BASE, noamp)
    hs_wt = meta[meta.group.isin(["HS", "WT_strict"])]
    fit_and_record("M5_alleles", M1.replace("HS +", "E545K + E542K +", 1),
                   hs_wt)
    fit_and_record("M6_vs_otherPIK3CA",
                   M1.replace("HS +", "HS + otherPIK3CA +", 1), meta)

    # per-gene models
    for gene in sig:
        col = f"g_{gene}"
        if col not in meta.columns:
            continue
        sub = meta.rename(columns={col: "y"})
        def grun(tag, df, form):
            d = df.dropna(subset=["cnv3q26"])
            m = smf.ols(form.replace("state_score", "y"), data=d).fit()
            results.extend(term_table(m, tag, col, len(d)))
        # G5/G6 formulas derive from M1 (state_score ~ ...); rename endpoint
        grun("G1_3q26", sub, M1)
        grun("G2_SCC_only", sub[sub.histology == "SCC"], M1)
        grun("G5_alleles", sub[sub.group.isin(["HS", "WT_strict"])],
             M1.replace("HS +", "E545K + E542K +", 1))
        grun("G6_vs_other", sub, M1.replace("HS +", "HS + otherPIK3CA +", 1))

    res = pd.DataFrame(results)
    res.to_csv(os.path.join(OUT, "a21_n1_sensitivity_results.tsv"), sep="\t",
               index=False)

    key = res[(res.endpoint == "state_score") &
              (res.term.isin(["HS", "E545K", "E542K", "otherPIK3CA",
                              "cnv3q26", "burden_z"]))]
    print("\n== state_score key terms ==")
    print(key.to_string(index=False))

    gk = res[(res.endpoint != "state_score") &
             (res.term.isin(["HS", "E545K", "E542K", "otherPIK3CA"]))]
    piv = gk.pivot_table(index="endpoint", columns=["model", "term"],
                         values="beta")
    pp = gk.pivot_table(index="endpoint", columns=["model", "term"],
                        values="p")
    print("\n== per-gene betas ==")
    print(piv.round(3).to_string())
    print("\n== per-gene p ==")
    print(pp.applymap(lambda x: f"{x:.2g}").to_string())
    print("\nsaved: a21_n1_sensitivity_results.tsv, a21_n1_state_scores.tsv")


if __name__ == "__main__":
    main()
