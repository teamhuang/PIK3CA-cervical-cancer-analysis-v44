"""a84c — precise R11 (residue 11) audit across cohorts + HS group."""
import pandas as pd, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
g = pd.read_csv(ROOT/"analysis/genotype_groups_3cohorts.tsv", sep="\t")

# match R11 followed by letter or end, NOT R115/R119 etc.
RX = re.compile(r"(?:^|;)R11[A-Z*]")
def has_r11(s):
    if pd.isna(s): return False
    return bool(RX.search(str(s)))

# also flag R11W/R11Q specifically
def has_r11wq(s):
    if pd.isna(s): return False
    return any(tok in ("R11W","R11Q","R11*","R11H","R11C") for tok in str(s).split(";"))

print("=== per-cohort R11 (residue 11, not R115/R119) ===")
for co in sorted(g.cohort.unique()):
    sub = g[g.cohort==co].copy()
    sub["r11"] = sub.protein_changes.fillna("").apply(has_r11)
    sub["r11wq"] = sub.protein_changes.fillna("").apply(has_r11wq)
    n = int(sub.r11.sum())
    nwq = int(sub.r11wq.sum())
    print(f"[{co}] n_total={len(sub)}  R11*={n}  R11W/Q/H/C={nwq}")
    if n:
        print(sub[sub.r11][["patientId","PIK3CA_group","protein_changes"]].to_string(index=False))

print("\n=== TCGA-CESC HS (helical) composition by allele ===")
cesc = g[g.cohort=="cesc_tcga_pan_can_atlas_2018"]
hs = cesc[cesc.PIK3CA_group=="HS"].copy()
def classify_alleles(s):
    toks = str(s).split(";")
    helical = [t for t in toks if any(t.startswith(p) for p in ["E542","E545","R539","E543"])]
    kinase  = [t for t in toks if any(t.startswith(p) for p in ["H1047","C420","N345","D566","M93","R93"])]
    return helical, kinase
rows = []
for _, r in hs.iterrows():
    hel, kin = classify_alleles(r.protein_changes)
    rows.append({"patientId": r.patientId, "hel": ";".join(hel), "kin": ";".join(kin),
                 "all": r.protein_changes})
d = pd.DataFrame(rows)
print(d.head(30).to_string(index=False))
print(f"\nHS patients without ANY canonical helical allele (would need R11*/other to be HELICAL): {int((d.hel=='').sum())}")
print(d[d.hel==""].to_string(index=False))
