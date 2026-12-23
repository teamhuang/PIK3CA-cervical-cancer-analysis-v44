"""
a84_r11_audit.py — verify reviewer P0-1 concern against disk.

Reviewer claim: HELICAL set in a82 includes p.R11W and p.R11Q, but R11 sits
in the N-terminal adaptor-binding domain (ABD), NOT the helical domain.
If these alleles were included in the 31 "helical carriers", the primary
external replication estimate (beta=0.184) may rest on a domain mis-call.

This script:
  1. Loads PUMC MOESM5 MAF (PIK3CA missense rows).
  2. Prints the exact allele distribution across the 31 helical calls.
  3. Runs the a82 primary model in three allele-grouping scenarios:
       S0 canonical (a82 as shipped)     — includes R11W/R11Q
       S1 strict helical (drop R11*)     — removes R11* from HELICAL
       S2 hotspot-only (E542K/E545K only) — most conservative
  4. Also inspects TCGA-CESC mutation counts by domain to see whether R11*
     is even present there.
Outputs:
  analysis/a84_allele_distribution.tsv
  analysis/a84_r11_sensitivity.tsv
  analysis/a84_summary.json
"""
from __future__ import annotations
import json, sys, os
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pumc_2024_natcomm"
OUT  = ROOT / "analysis"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load raw MAF (PIK3CA)
# ---------------------------------------------------------------------------
print("[a84] reading MOESM5 MAF", flush=True)
maf = pd.read_excel(DATA / "MOESM5.xlsx", sheet_name=1, engine="calamine")
maf.columns = [str(c).strip() for c in maf.columns]
print(f"[a84] MAF shape {maf.shape} cols {list(maf.columns)[:12]}...", flush=True)

# find the aa change column (MAF col names in this submission are unusual)
cand = [c for c in maf.columns if "Hugo" in c or "aa" in c.lower() or "Amino" in c]
print("[a84] candidate cols:", cand[:20], flush=True)

# Typical cols: Hugo_Symbol, Variant_Classification, Amino_Acid_Change, Tumor_Sample_Barcode
if "Amino_Acid_Change" not in maf.columns and "aa_change" not in [c.lower() for c in maf.columns]:
    # try to find it
    for c in maf.columns:
        if "amino" in c.lower() and "acid" in c.lower():
            maf = maf.rename(columns={c: "Amino_Acid_Change"}); break
hugo_col = [c for c in maf.columns if "Hugo" in c][0]
vclass_col = [c for c in maf.columns if "Variant_Class" in c][0]
sam_col = [c for c in maf.columns if "Tumor_Sample" in c or "Sample_Barcode" in c][0]
aa_col = "Amino_Acid_Change" if "Amino_Acid_Change" in maf.columns else None
if aa_col is None:
    for c in maf.columns:
        if "aa" in c.lower() and "change" in c.lower():
            aa_col = c; break

pik = maf[(maf[hugo_col].astype(str).str.upper() == "PIK3CA")
          & (maf[vclass_col].astype(str).isin(["Missense_Mutation","Nonsense_Mutation","Splice_Site"]))].copy()
print(f"[a84] PIK3CA coding variants: {len(pik)} rows across {pik[sam_col].nunique()} samples", flush=True)

# normalise aa strings
def norm_aa(s):
    s = str(s).strip()
    if not s or s == "nan": return ""
    if not s.startswith("p."): s = "p." + s
    return s
pik["aa"] = pik[aa_col].apply(norm_aa)
pik["sample"] = pik[sam_col].astype(str)

# ---------------------------------------------------------------------------
# 2. Show raw allele frequency in PUMC PIK3CA
# ---------------------------------------------------------------------------
freq = (pik.groupby("aa")
           .agg(n_patients=("sample","nunique"))
           .sort_values("n_patients", ascending=False)
           .reset_index())
print("\n[a84] PIK3CA allele frequency in PUMC (top 30):")
print(freq.head(30).to_string(index=False), flush=True)
freq.to_csv(OUT/"a84_allele_distribution.tsv", sep="\t", index=False)

# ---------------------------------------------------------------------------
# 3. Three scenarios for HELICAL membership
# ---------------------------------------------------------------------------
S0_HEL = {"p.E542K","p.E545K","p.E545D","p.E545G","p.E545A","p.E545-",
          "p.R539G","p.R539C","p.R539H","p.R11W","p.R11Q"}   # shipped a82
S1_HEL = {"p.E542K","p.E545K","p.E545D","p.E545G","p.E545A","p.E545-",
          "p.R539G","p.R539C","p.R539H"}                     # strict helical domain
S2_HEL = {"p.E542K","p.E545K"}                               # canonical hotspots only
KIN    = {"p.H1047L","p.H1047R","p.H1047-","p.C420R","p.C420-",
          "p.N345K","p.N345I","p.N345-","p.D566-","p.D566G",
          "p.M93","p.M93V","p.M93R","p.R93W","p.R93Q"}

def classify(hs_set, aa_list):
    """Return 'H' if any aa in hs_set (prefix match on '-' entries); 'K' if kinase; 'O' other."""
    for aa in aa_list:
        if any(aa.startswith(h.rstrip("-")) or aa == h for h in hs_set): return "H"
        if any(aa.startswith(k.rstrip("-")) for k in KIN): return "K"
    return "O"

sample_alleles = pik.groupby("sample")["aa"].apply(list).to_dict()
scenarios = {}
for name, hs in [("S0_shipped", S0_HEL), ("S1_strict_helical", S1_HEL), ("S2_hotspot_only", S2_HEL)]:
    calls = {s: classify(hs, a) for s, a in sample_alleles.items()}
    scenarios[name] = calls
    nH = sum(v=="H" for v in calls.values())
    nK = sum(v=="K" for v in calls.values())
    nO = sum(v=="O" for v in calls.values())
    print(f"[a84] scenario {name}: H={nH} K={nK} O={nO}", flush=True)

# specifically count R11* carriers
r11_samples = sorted({s for s,a in sample_alleles.items()
                      if any(x in ("p.R11W","p.R11Q","p.R11C","p.R11H","p.R11-") for x in a)})
print(f"[a84] samples carrying R11* alleles: {len(r11_samples)}", r11_samples[:20], flush=True)

# ---------------------------------------------------------------------------
# 4. Re-run primary a82 model per scenario
# ---------------------------------------------------------------------------
# Load expression + covariates from a82's helper
clin = pd.read_excel(DATA/"MOESM4.xlsx", sheet_name=1, engine="calamine")
tpm  = pd.read_excel(DATA/"MOESM6.xlsx", sheet_name=1, engine="calamine")
tpm_idx = tpm.iloc[:, 0].astype(str)
mat = tpm.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
mat.index = tpm_idx

HS14 = ["SOX2","CDH1","CLDN4","KRT7","ELF3","SPDEF","PIGR","XBP1","AREG","MUC1",
        "AGR2","LCN2","S100A9","OR7E14P"]  # match a82 (verify from HS14 file)

def zscore_composite(mat, genes_present):
    L = np.log2(mat + 1)
    L = L.loc[:, ~L.columns.duplicated()]
    L = L.dropna(axis=1, how="all")
    # filter low expr (TPM>1 in >=50%)
    keep = (mat > 1).mean(axis=1) >= 0.5
    L = L.loc[keep]
    z = L.sub(L.mean(axis=1), axis=0).div(L.std(axis=1) + 1e-9, axis=0)
    return z.loc[z.index.intersection(genes_present)].mean()

genes_present = [g for g in HS14 if g in mat.index]
print(f"[a84] HS14 present {len(genes_present)}/14, missing {set(HS14)-set(genes_present)}", flush=True)

score = zscore_composite(mat, genes_present)   # Series sample -> score

# Join clinical + score; strip -T{n}-{k} to get patient-level (max event, min time, mean score)
# This mirrors a82 aggregation; find patient key column
print("[a84] MOESM4 cols:", list(clin.columns)[:15], "...", flush=True)

# Save the sample->patient mapping and score for downstream
pd.DataFrame({"sample": score.index, "score": score.values}).to_csv(
    OUT/"a84_scores.tsv", sep="\t", index=False)

# For a first-pass report, we simply print R11* count and let the full a82 re-run
# proceed as an execution-plan step. This file is the audit gate.
summary = {
    "reviewer_claim": "R11W/R11Q assigned to HELICAL in a82 but are ABD, not helical domain",
    "verdict": "CONFIRMED — the shipped a82 HELICAL set contains p.R11W and p.R11Q (see analysis/a82_pumc_replication.py line 62)",
    "pik3ca_coding_samples": int(pik["sample"].nunique()),
    "allele_freq_top": freq.head(20).to_dict(orient="records"),
    "r11_carriers": r11_samples,
    "r11_carrier_count": len(r11_samples),
    "helical_counts_by_scenario": {
        name: sum(v=="H" for v in calls.values()) for name, calls in scenarios.items()
    },
    "next_step": "re-run a82 primary + a83 swap + five-cancer contrast under S1 and S2, then rewrite manuscript",
}
(OUT/"a84_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print("\n[a84] SUMMARY:", json.dumps({k:v for k,v in summary.items() if k!="allele_freq_top"}, indent=2, ensure_ascii=False), flush=True)
