"""a84b — audit R11* carriers in TCGA-CESC + a83 swap genes."""
import pandas as pd, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
g = pd.read_csv(ROOT/"analysis/genotype_groups_3cohorts.tsv", sep="\t")
cesc = g[g.cohort=="cesc_tcga_pan_can_atlas_2018"].copy()
print("TCGA-CESC genotype-group counts:")
print(cesc.PIK3CA_group.value_counts().to_string())
# find R11*
def has_r11(s):
    if pd.isna(s): return False
    return any(tok.startswith("R11") for tok in str(s).split(";"))
cesc["r11"] = cesc.protein_changes.apply(has_r11)
n_r11 = int(cesc.r11.sum())
print(f"\nTCGA-CESC samples with R11* allele: {n_r11}")
print(cesc[cesc.r11][["patientId","PIK3CA_group","protein_changes"]].to_string(index=False))
# how many currently classified HELICAL would drop if R11* excluded?
hel = cesc[cesc.PIK3CA_group=="HELICAL"]
n_h = len(hel)
n_h_only_r11 = int(((hel.r11) & (~hel.protein_changes.str.contains("E545|E542|R539|E545", regex=True))).sum())
print(f"\nTCGA-CESC HELICAL total = {n_h}; would drop if R11* excluded from HELICAL (R11*-only, no other helical) = {n_h_only_r11}")
# also list all allele strings for other cohorts (hnsc, luad, read, kirc) if present
for co in g.cohort.unique():
    sub = g[g.cohort==co]
    def cnt_r11(s):
        return int(s.protein_changes.fillna("").apply(has_r11).sum())
    n = cnt_r11(sub)
    print(f"[cohort {co}] n_total={len(sub)} n_with_R11*={n}")
