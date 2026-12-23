#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analysis 08: TCGA-CESC PIK3CA-HS vs WT_strict expression regression (Aim 3, TCGA arm).
Model (pre-registered primary):
  log2CPM(gene) ~ HS + histology + HPV_stratum + stage + age
Groups from analysis/genotype_groups_3cohorts.tsv (cesc_tcga_gdc cohort);
HS_other/KD/OTHER/TRUNC/AMP excluded from the primary contrast.
OLS via closed-form matrix algebra, chunked; BH-FDR over genes.
Output: analysis/tcga_hs_expression_results.tsv + design summary.
"""
import csv, os, sys, math
import numpy as np
import openpyxl
from scipy import stats
csv.field_size_limit(10**7)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")

STUDY = "cesc_tcga_gdc"
COUNTS = os.path.join(OUT, "tcga_cesc_rna_counts.tsv")
SAMPLEMAP = os.path.join(OUT, "tcga_cesc_rna_samplemap.tsv")
GROUPS = os.path.join(OUT, "genotype_groups_3cohorts.tsv")
CLIN = os.path.join(ROOT, "data", "tcga_cesc", "gdc_clinical_cesc.tsv")
HPV_XLSX = os.path.join(ROOT, "data", "tcga_cesc",
                        "HPV_status_TCGA-CESC_ppat1008468_s009.xlsx")


def patient_of_sample(s):
    return "-".join(s.split("-")[:3])


def hpv_stratum(h):
    h = (h or "").upper()
    if h.startswith("HPV16"):
        return "HPV16"
    if h.startswith("HPV18") or h.startswith("HPV45"):
        return "HPV18/45"
    if h.startswith("HPV"):
        return "other-hr"
    if "NEG" in h:
        return "HPV-neg"
    return None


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
        p = patient_of_sample(str(r[i_s]).strip())
        st = hpv_stratum(str(r[i_h] or ""))
        if st and st != "HPV-neg":
            pat[p] = st
        elif p not in pat:
            pat[p] = st
    return pat


def load_clin():
    """case -> (age_years, histology3, stage_early_adv)"""
    out = {}
    with open(CLIN, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            case = r.get("submitter_id", "")
            if not case:
                continue
            age = r.get("demographic.age_at_index", "")
            try:
                age = float(age) if age not in ("", "NA", None) else np.nan
            except ValueError:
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
            stage = (r.get("diagnoses.0.ajcc_pathologic_stage", "") or "") + \
                    (r.get("diagnoses.0.figo_stage", "") or "")
            m = re.search(r"(?:stage\s*)?([IV]+)", stage, re.I) if stage else None
            rom = m.group(1).upper() if m else ""
            if rom.startswith(("I",)) and rom not in ("II", "III", "IV"):
                stg = "early"
            elif rom.startswith("II") and not rom.startswith("III"):
                stg = "early"
            elif rom.startswith("III") or rom.startswith("IV"):
                stg = "advanced"
            else:
                stg = ""
            out[case] = (age, hist, stg)
    return out


import re  # noqa: E402


def main():
    # groups
    grp = {}
    with open(GROUPS, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["cohort"] == STUDY:
                grp[r["patientId"]] = r["PIK3CA_group"]
    hpv = load_hpv()
    clin = load_clin()

    # sample map & overlap
    samples, keep = [], []
    with open(SAMPLEMAP, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            samples.append(r["sample"])
    for s in samples:
        p = patient_of_sample(s) if s.startswith("TCGA-") and len(s.split("-")) > 3 else s
        g = grp.get(p)
        if g in ("HS", "WT_strict"):
            keep.append((s, p, g))
    print(f"usable samples (HS or WT_strict with RNA): {len(keep)}")

    # single pass: build count matrix for kept samples (NA -> 0), then CPM filter
    keep_samples = [k[0] for k in keep]
    sidx = {s: i for i, s in enumerate(keep_samples)}
    counts_rows = []
    keep_genes_tmp = []
    with open(COUNTS, encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t")
        hdr = next(rd)
        colidx = {c: i for i, c in enumerate(hdr)}
        for row in rd:
            g = row[0]
            vals = np.empty(len(keep_samples))
            ok = True
            for s, j in sidx.items():
                v = row[colidx[s]] if colidx[s] < len(row) else "NA"
                if v in ("NA", "", "NaN"):
                    vals[j] = 0.0
                else:
                    vals[j] = float(v)
            counts_rows.append(vals)
            keep_genes_tmp.append(g)
    CNT = np.array(counts_rows)  # G x n
    lib = CNT.sum(axis=0)
    CPM = CNT / lib[None, :] * 1e6
    mask = np.mean(CPM > 1, axis=1) >= 0.2
    keep_genes = [g for g, m in zip(keep_genes_tmp, mask) if m]
    Y = np.log2(CPM[mask] + 1)
    print(f"genes passing CPM filter: {Y.shape[0]}")

    # design matrix
    n = len(keep)
    X_rows = []
    names = ["HS"]
    for s, p, g in keep:
        c, h, stg = clin.get(p, (np.nan, "OTHER", ""))
        hv = hpv.get(p) or "unknown"
        X_rows.append((1.0 if g == "HS" else 0.0, c, h, hv, stg))
    # encode
    hists = sorted({r[2] for r in X_rows})
    hpvs = sorted({r[3] for r in X_rows})
    stgs = sorted({r[4] for r in X_rows if r[4]}) or [""]
    age = np.array([r[1] for r in X_rows], dtype=float)
    age_mean = np.nanmean(age)
    age = np.where(np.isnan(age), age_mean, age)
    age = (age - age.mean()) / age.std()

    X = [np.ones(n), np.array([1.0 if r[0] else 0.0 for r in X_rows]), age]
    names = ["intercept", "HS", "age_z"]
    for h in hists[1:]:
        X.append(np.array([1.0 if r[2] == h else 0.0 for r in X_rows]))
        names.append(f"hist_{h}")
    for v in hpvs[1:]:
        X.append(np.array([1.0 if r[3] == v else 0.0 for r in X_rows]))
        names.append(f"hpv_{v.replace('/', '_')}")
    for v in stgs:
        if v:
            X.append(np.array([1.0 if r[4] == v else 0.0 for r in X_rows]))
            names.append(f"stage_{v}")
    X = np.column_stack(X)  # n x p
    p = X.shape[1]
    i_hs = names.index("HS")
    print(f"design: n={n}, p={p}, cols={names}")
    hs_n = sum(1 for r in X_rows if r[0] == 1.0)
    wt_n = n - hs_n
    print(f"HS={hs_n}, WT_strict={wt_n}")
    for h in hists:
        print(f"  hist {h}: {sum(1 for r in X_rows if r[2]==h)}")
    for v in hpvs:
        print(f"  hpv {v}: {sum(1 for r in X_rows if r[3]==v)}")

    # OLS closed form, chunked
    pinvX = np.linalg.pinv(X)          # p x n
    XtX_inv = np.linalg.inv(X.T @ X)   # p x p = (X'X)^-1
    resid_df = n - p
    B = np.zeros((Y.shape[0], p))
    SE = np.zeros((Y.shape[0], p))
    chunk = 2000
    for i0 in range(0, Y.shape[0], chunk):
        Yc = Y[i0:i0 + chunk]                       # g x n
        Bc = (Yc @ pinvX.T)                         # g x p
        R = Yc.T - X @ Bc.T                         # n x g
        rss = (R ** 2).sum(axis=0)                  # g
        s2 = rss / resid_df
        se_scale = np.sqrt(np.diag(XtX_inv))        # p
        SE[i0:i0 + chunk] = np.sqrt(s2)[:, None] * se_scale[None, :]
        B[i0:i0 + chunk] = Bc
    T = B / SE
    P = 2 * stats.t.sf(np.abs(T), resid_df)
    # BH FDR over genes for HS column
    pvals = P[:, i_hs]
    order = np.argsort(pvals)
    m = len(pvals)
    fdr = np.empty(m)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = m - rank
        prev = min(prev, pvals[i] * m / k)
        fdr[i] = prev

    with open(os.path.join(OUT, "tcga_hs_expression_results.tsv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["gene", "beta_HS", "SE_HS", "t_HS", "p_HS", "FDR_BH"] +
                   [f"beta_{x}" for x in names])
        for gi, g in enumerate(keep_genes):
            w.writerow([g, f"{B[gi, i_hs]:.4f}", f"{SE[gi, i_hs]:.4f}",
                        f"{T[gi, i_hs]:.3f}", f"{P[gi, i_hs]:.3e}", f"{fdr[gi]:.3e}"] +
                       [f"{B[gi, j]:.4f}" for j in range(p)])

    sig = int((fdr < 0.05).sum())
    print(f"\nHS-associated genes FDR<0.05: {sig}")
    top = np.argsort(pvals)[:20]
    print("top 20 by p:")
    for i in top:
        print(f"  {keep_genes[i]:12s} beta={B[i, i_hs]:+.3f} p={P[i, i_hs]:.2e} FDR={fdr[i]:.2e}")


if __name__ == "__main__":
    main()
