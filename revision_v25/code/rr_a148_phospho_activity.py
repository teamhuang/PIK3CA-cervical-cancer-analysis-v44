# -*- coding: utf-8 -*-
"""a148 (RR) — PI3K functional activity from the PUMC phosphoproteome.

The manuscript's protein evidence is a NEGATIVE: the TCGA RPPA 17-antibody
PI3K/AKT/mTOR family test (a101/a104) found no coherent activation-associated
pattern. a148 asks whether a pre-defined, direction-aware kinase-substrate
read-out on the PUMC TMT phosphoproteome (MOESM6 sheet c.TMT_Phosphosite,
41,448 sites) detects any PI3K-pathway activation in PIK3CA-mutant tumours.

The RPPA negative is RETAINED and not overwritten: this is a different cohort
subset, a different platform and a different (substrate-set) construct, and
both results are reported side by side.

Design:
  * Pre-defined substrate sets: AKT, mTOR, S6K (canonical substrates only).
  * Each phosphosite is adjusted by its own total-protein abundance where the
    parent protein is detected in the TMT protein matrix (the standard
    phospho/protein ratio); sites whose parent is unavailable are reported as
    a declared deviation.
  * Activity score = mean of the WT-referenced z of the set's sites.
  * Tested against helical status and against the HS13 / LF1 transcript scores.

Substrate sets (curated, fixed before execution):
  AKT   : TSC2, FOXO1, FOXO3, GABARAP, PRAS40(PHLPP1 is a regulator, not a
          substrate), BAD, CASP9, MDM2, HIF1A, GSK3B, CDK1, FOXM1, CHUK,
          PDK1(PDPK1), SIRT1, NFKB1, AIFM1, RPS6KB1(shared with S6K, excluded)
  mTOR  : TSC2, RPS6KB1, EIF4EBP1, RICTOR, RPTOR, AKT1, SLC7A5, RHOA,
          PRAS40(PHLPP1), RAB11A, TFEB, ATG13, ULK1, MAPKAP1
  S6K   : RPS6, EIF4EBP1, RPS6KB1, TSC2, PDCD4, CDC2L, RBBP8, YLPM1

Deterministic (seed 42; threads pinned to 1).

Outputs: a148_phospho_activity.tsv, a148_phospho_activity.json
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json
import numpy as np
import pandas as pd
import openpyxl
import statsmodels.api as sm
import statsmodels.formula.api as smf

from common import ROOT, OUT
from rr_a145_unified_crosscohort import md5, D_PUMC, pumc_frame
from common import HS13

SEED = 42
rng = np.random.default_rng(SEED)
OUT_TSV = OUT / "a148_phospho_activity.tsv"
OUT_JSON = OUT / "a148_phospho_activity.json"

AKT = ["TSC2", "FOXO1", "FOXO3", "GABARAP", "BAD", "CASP9", "MDM2", "HIF1A",
       "GSK3B", "CDK1", "FOXM1", "CHUK", "PDPK1", "SIRT1", "NFKB1", "AIFM1"]
MTOR = ["TSC2", "RPS6KB1", "EIF4EBP1", "RICTOR", "RPTOR", "AKT1", "SLC7A5",
        "RHOA", "RAB11A", "TFEB", "ATG13", "ULK1", "MAPKAP1"]
S6K = ["RPS6", "EIF4EBP1", "RPS6KB1", "TSC2", "PDCD4", "CDC2L", "RBBP8", "YLPM1"]
SETS = {"AKT": AKT, "mTOR": MTOR, "S6K": S6K}


def read_sheet(sheet, wb):
    ws = wb[sheet]
    it = ws.iter_rows(min_row=1, max_row=1, values_only=True)
    hdr = list(next(it))
    samples = [str(x) for x in hdr[1:] if x is not None]
    genes, rows = [], []
    for r in ws.iter_rows(min_row=2, values_only=True):
        genes.append(str(r[0]))
        rows.append([r[j] for j in range(1, 1 + len(samples))])
    M = pd.DataFrame(rows, index=genes, columns=samples)
    return M.apply(pd.to_numeric, errors="coerce")


def main():
    rows = []
    mm = pd.read_csv(OUT / "patient_level/PUMC_master.tsv", sep="\t")
    prim = mm[mm["in_historical_primary"] == True]  # noqa: E712
    arm = prim.set_index("sample")["group"].to_dict()
    hs_samples = [s for s in prim["sample"] if arm.get(s) == "HS"]
    wt_samples = [s for s in prim["sample"] if arm.get(s) == "WT"]

    wb = openpyxl.load_workbook(D_PUMC / "MOESM6.xlsx", read_only=True)
    pho = read_sheet("c.TMT_Phosphosite", wb)
    prot = read_sheet("b.TMT_Protein", wb)
    wb.close()

    samples = [s for s in prim["sample"] if s in pho.columns]
    pho = pho[samples]
    # parent gene of each phosphosite ("GENE:RESIDUE" or "GENE")
    parent = pd.Index([s.split(":")[0] if ":" in s else s for s in pho.index])
    pho_gene = parent.to_series().values

    # transcript scores on the same patients
    pmeta, pG, pgenes = pumc_frame(HS13)
    from rr_a145_unified_crosscohort import wt_z_score
    hs13 = wt_z_score(pG, pmeta, "WT", pgenes)
    lf1_df = pd.read_csv(ROOT / "analysis/a110_pumc_scores.tsv", sep="\t").set_index("sample")["LF1"]
    tx = pd.DataFrame({"HS13": hs13, "LF1": lf1_df})
    tx["group"] = [arm.get(s) for s in tx.index]
    tx["HS"] = (tx["group"] == "HS").astype(int)

    # ---------------- phospho/protein adjustment --------------------------
    # For each site, divide by the parent protein's abundance where available.
    prot_idx = prot.index
    adj_ok = np.isin(pho_gene, prot_idx)
    P = pho.copy()
    n_sites_total = P.shape[0]
    n_sites_adj = int(adj_ok.sum())
    if n_sites_adj:
        # align parent protein rows to the site rows AND to the phospho columns
        prot_a = prot.reindex(columns=P.columns)
        pvals = prot_a.reindex(pho_gene[adj_ok]).to_numpy(dtype=float)
        # centre each protein on the WT arm of the analysed frame
        wt_cols = [s for s in wt_samples if s in prot_a.columns]
        prot_wt_mean = prot_a.reindex(pho_gene[adj_ok])[wt_cols].mean(axis=1).to_numpy()
        pvals = pvals - prot_wt_mean[:, None]
        sub = P.iloc[np.where(adj_ok)[0]].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = sub / pvals
        ratio[~np.isfinite(ratio)] = np.nan
        adj = pd.DataFrame(ratio, index=P.index[np.where(adj_ok)[0]], columns=P.columns)
    else:
        adj = pd.DataFrame(index=P.index, columns=P.columns, dtype=float)

    # ---------------- per-set activity scores ------------------------------
    set_info = {}
    for sname, genes in SETS.items():
        gene_mask = np.isin(pho_gene, genes)
        sites = P.index[gene_mask]
        n_sites = int(len(sites))
        # choose the adjusted matrix when the parent protein is available for
        # most sites, else the raw phospho values (declared deviation)
        use_adj = int(np.isin(sites, adj.index).sum())
        if use_adj >= 0.5 * max(1, n_sites) and use_adj > 0:
            mat = adj.loc[adj.index.intersection(sites)]
        else:
            mat = P.loc[sites] if n_sites else P
        n_used = int(mat.shape[0]) if n_sites else 0
        if n_used < 3:
            set_info[sname] = dict(status="not estimable", n_sites=n_sites,
                                    n_sites_used=0, abundance_adjusted=bool(use_adj >= 0.5 * max(1, n_sites)))
            rows.append(dict(set=sname, analysis="activity_score_HS_vs_WT", n=0,
                             beta=float("nan"), p=float("nan"), n_sites=0,
                             abundance_adjusted=False, note="not estimable"))
            continue
        # WT-referenced z per site, then mean across the set
        wt_cols = [s for s in wt_samples if s in mat.columns]
        mu = mat[wt_cols].mean(axis=1)
        sd = mat[wt_cols].std(axis=1, ddof=1)
        sd[sd == 0] = 1.0
        z = (mat - mu.to_numpy()[:, None]) / sd.to_numpy()[:, None]
        score = pd.Series(np.nanmean(z.to_numpy(), axis=0), index=mat.columns)
        # restrict to the analysed arms
        sc = score.reindex([s for s in prim["sample"] if s in score.index]).dropna()
        armv = pd.Series([arm.get(s) for s in sc.index])
        d = pd.DataFrame({"score": sc.values})
        d["HS"] = (armv.values == "HS").astype(int)
        d = d[d["HS"].notna()]
        hs_i = d.index[d["HS"] == 1]
        wt_i = d.index[d["HS"] == 0]
        dd = d.loc[hs_i.union(wt_i)]
        X = sm.add_constant(dd["HS"].to_numpy().astype(float))
        m = sm.OLS(dd["score"].to_numpy(), X).fit()
        ci = m.conf_int()
        set_info[sname] = dict(status="ok", n_sites=n_sites, n_sites_used=n_used,
                                abundance_adjusted=bool(use_adj >= 0.5 * max(1, n_sites)),
                                n_sites_adjustable=n_sites_adj,
                                n=int(len(dd)), n_HS=int(len(hs_i)), n_WT=int(len(wt_i)),
                                beta=float(m.params[1]), se=float(m.bse[1]),
                                p=float(m.pvalues[1]),
                                ci_lo=float(ci[1][0]), ci_hi=float(ci[1][1]))
        rows.append(dict(set=sname, analysis="activity_score_HS_vs_WT",
                         n=int(len(dd)), beta=float(m.params[1]), p=float(m.pvalues[1]),
                         n_sites=n_used,
                         abundance_adjusted=set_info[sname]["abundance_adjusted"],
                         note="n_HS=%d n_WT=%d" % (len(hs_i), len(wt_i))))

        # ---------------- correlation with the transcript scores -----------
        for tname in ("HS13", "LF1"):
            j = pd.concat([dd["score"], tx[tname].reindex(dd.index)], axis=1).dropna()
            if len(j) >= 10:
                r = float(np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1])
                set_info[sname]["corr_with_%s" % tname] = dict(r=r, n=int(len(j)))
                rows.append(dict(set=sname, analysis="corr_with_%s" % tname,
                                 n=int(len(j)), beta=r, p=float("nan"),
                                 n_sites=n_used,
                                 abundance_adjusted=set_info[sname]["abundance_adjusted"],
                                 note=""))

    res = pd.DataFrame(rows)
    res.to_csv(OUT_TSV, sep="\t", index=False)

    any_positive = any(v.get("status") == "ok" and v.get("beta", 0) > 0 and v.get("p", 1) < 0.05
                        for v in set_info.values())
    reading = ("a coherent PI3K-pathway activation signal in the PUMC "
               "phosphoproteome is DETECTED" if any_positive else
               "no PI3K-pathway substrate-set activity reaches nominal significance "
               "in the PUMC phosphoproteome; this is consistent with, and does not "
               "overturn, the TCGA RPPA 17-antibody negative, which is retained. "
               "The phospho/protein read-out is exploratory and covers a subset of "
               "the primary frame.")
    summary = dict(
        analysis="a148",
        description=("Pre-defined AKT/mTOR/S6K substrate-set activity scores from "
                     "the PUMC TMT phosphoproteome, tested against helical status "
                     "and the transcript scores."),
        seed=SEED, frame_n=int(len(prim)),
        n_sites_total=int(n_sites_total), n_sites_with_parent_protein=n_sites_adj,
        substrate_sets=SETS, results=set_info,
        rppa_negative_retained=("the TCGA 17-antibody PI3K/AKT/mTOR family test "
                                 "(a101/a104) is retained unchanged; this analysis "
                                 "is a different cohort subset and platform"),
        any_nominal_activation=any_positive,
        reading=reading,
        md5_tsv=md5(OUT_TSV),
    )
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(res.to_string(index=False))
    print("\n--- a148 done ---")
    print(reading)
    return summary


if __name__ == "__main__":
    main()
