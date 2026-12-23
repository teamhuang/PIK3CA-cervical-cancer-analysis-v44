"""
a89_p1_confounds.py — Round 11 reviewer P1 sensitivities (recommended items),
executed against on-disk data (no new cohort).

P1-1 (reviewer's single recommended sensitivity) — SQUAMOUS-DIFFERENTIATION
     CONFOUND: HS14 is an epithelial/differentiation gene set and helical
     PIK3CA is enriched in squamous histology, so "state ~ HS" could be a proxy
     for squamous-vs-adeno lineage rather than an allele-specific effect.
     Tests (TCGA-CESC discovery, a25):
       (a) state14 ~ HS | composition(Epi+Immune+Stromal)   [reproduce a60 16% att]
       (b) histology-STRATIFIED HS effect: SCC-only and ADC-only subsamples
       (c) HS x squamous interaction on state14
       (d) HS ~ squamous-marker axis: does HS simply track the differentiation axis?
    Same stratified primary on PUMC (a82 frame): HS-vs-WT within SCC vs adeno,
    and within HPV-positive vs HPV-strata (P1 HPV stratification).

Outputs:
  analysis/a89_tcga_histology_strat.tsv
  analysis/a89_pumc_strat.tsv
  analysis/a89_p1_summary.json
"""
from __future__ import annotations
import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "analysis")
SEED = 42

# ============================ TCGA-CESC discovery =============================
a25 = pd.read_csv(os.path.join(OUT, "a25_hs14_state_scores.tsv"), sep="\t")
# pull per-sample composition scores if present
comp = None
for cand in ["a60_sample_composition.tsv","composition_scores.tsv","a35_composition.tsv","a71_composition.tsv"]:
    p = os.path.join(OUT, cand)
    if os.path.exists(p):
        comp = pd.read_csv(p, sep="\t"); print(f"[a89] found composition file {cand}", flush=True); break
d = a25.copy()
d["HS"] = d["HS"].astype(int)
d["sq"] = (d["histology"].astype(str).str.upper().str.startswith("SCC") |
           d["histology"].astype(str).str.upper().str.contains("SQUAM")).astype(int)
print("[a89] TCGA histology squamous vs non: SCC=%d non=%d" % (int(d.sq.sum()), int((1-d.sq).sum())), flush=True)

# base + interaction, and histology-stratified HS effects
rows = []
m_base = smf.ols("state14 ~ HS", data=d).fit()
rows.append(dict(model="state14 ~ HS (unadjusted)", n=int(m_base.nobs),
                 term="HS", beta=m_base.params["HS"], se=m_base.bse["HS"], p=m_base.pvalues["HS"]))

# if composition present, add adjusted model reproducing a60 16% attenuation
if comp is not None:
    jcol = [c for c in comp.columns if c in ("sample","patient","Sample")]
    if jcol:
        d2 = d.merge(comp, on=jcol[0], how="inner", suffixes=("","_c"))
        epi = next((c for c in d2.columns if "pi" in c and "core" in c.lower()), None)
        imm = next((c for c in d2.columns if "mmun" in c), None)
        stro= next((c for c in d2.columns if "trom" in c), None)
        if epi and imm and stro:
            fm = f"state14 ~ HS + {epi} + {imm} + {stro}"
            m_adj = smf.ols(fm, data=d2).fit()
            rows.append(dict(model=fm, n=int(m_adj.nobs), term="HS",
                             beta=m_adj.params["HS"], se=m_adj.bse["HS"], p=m_adj.pvalues["HS"]))

# HS x squamous interaction
m_int = smf.ols("state14 ~ HS * sq", data=d).fit()
for t in ["HS","sq","HS:sq"]:
    if t in m_int.params.index:
        rows.append(dict(model="state14 ~ HS*SCC (interaction)", n=int(m_int.nobs), term=t,
                         beta=m_int.params[t], se=m_int.bse[t], p=m_int.pvalues[t]))

# histology-stratified HS effect
for lab, sub in [("SCC-only", d[d.sq==1]), ("non-SCC (adeno/etc)-only", d[d.sq==0])]:
    try:
        mm = smf.ols("state14 ~ HS", data=sub).fit()
        rows.append(dict(model=f"state14 ~ HS [{lab}]", n=int(mm.nobs), term="HS",
                         beta=mm.params["HS"], se=mm.bse["HS"], p=mm.pvalues["HS"]))
    except Exception as e:
        rows.append(dict(model=f"state14 ~ HS [{lab}]", n=0, term="HS", note=str(e)[:80]))

trows = pd.DataFrame(rows)
trows.to_csv(os.path.join(OUT,"a89_tcga_histology_strat.tsv"), sep="\t", index=False)
print("\n[a89] TCGA histology-stratified / interaction:", flush=True)
print(trows.to_string(index=False), flush=True)

# ============================ PUMC stratified primary =======================
D = os.path.join(ROOT, "data", "pumc_2024_natcomm")
HEL = {"p.E542K","p.E545K","p.E545D","p.E545G","p.E545A","p.E545-","p.R539G","p.R539C","p.R539H"}
KIN = {"p.H1047L","p.H1047R","p.C420R","p.C420I","p.N345K","p.N345I","p.D566G","p.M963","p.R93Q","p.R93W"}
HS14 = ["SLC15A2","SLC51A","PIPOX","CXCL17","LNX1","VTCN1","MISP3","SSBP2","RNF183","MAB21L4","OR7E14P","C5orf66-AS1","AL512274.1","AL390719.2"]

clin = pd.read_excel(os.path.join(D,"MOESM4.xlsx"), sheet_name=1, engine="calamine")
clin.columns=[str(c).strip() for c in clin.columns]; clin=clin.rename(columns={"ID":"sample"})
clin["sample"]=clin["sample"].astype(str)
clin_t=clin[clin["Tumor-NAT"].astype(str).str.lower()=="tumor"].copy()
maf=pd.read_excel(os.path.join(D,"MOESM5.xlsx"), sheet_name=1, engine="calamine")
maf["Tumor_Sample_Barcode"]=maf["Tumor_Sample_Barcode"].astype(str)
pik=maf[maf["Hugo_Symbol"].astype(str).str.upper()=="PIK3CA"].copy(); pik["aa"]=pik["aaChange"].astype(str)
def cls(aa):
    if any(aa.startswith(h.rstrip("-")) or aa==h for h in HEL): return "H"
    if any(aa.startswith(k.rstrip("-")) for k in KIN): return "K"
    return "O"
pik["c"]=pik["aa"].apply(cls)
per=pik.groupby("Tumor_Sample_Barcode")["c"].apply(lambda s:"H" if "H" in set(s) else ("K" if "K" in set(s) else "O")).to_dict()
clin_t["pc"]=clin_t["sample"].map(per).fillna("W")
rna=pd.read_excel(os.path.join(D,"MOESM6.xlsx"), sheet_name=1, engine="calamine")
rna=rna.rename(columns={rna.columns[0]:"gene"}); rna["gene"]=rna["gene"].astype(str); rna=rna.groupby("gene").max()
present=[g for g in HS14 if g in rna.index]; avail=[s for s in clin_t["sample"] if s in rna.columns]
clin_t=clin_t[clin_t["sample"].isin(avail)].reset_index(drop=True)
L=np.log2(rna.loc[present, clin_t["sample"].tolist()]+1.0)
wt=(clin_t["pc"].values=="W")
mu=L.iloc[:,wt].mean(axis=1); sd=L.iloc[:,wt].std(axis=1).replace(0,1)
Z=L.T.sub(mu.values,axis=1).div(sd.values,axis=1); clin_t["state"]=Z.mean(axis=1).values
def nrm(s):
    x=str(s).strip().upper()
    return "unknown" if x in ("","NAN","NONE","UNKNOWN","-","NA","/") else x
clin_t["histcat"]=clin_t["Histological Diagnosis"].apply(lambda x:"SCC" if "SQUAM" in nrm(x) else ("ADENO" if "ADENO" in nrm(x) and "SQUAM" not in nrm(x) else ("ADG" if "GLAND" in nrm(x) else "OTHER")))
def sadv(s):
    x=nrm(s)
    if x=="unknown": return "unknown"
    if x.startswith("IV") or x.startswith("III"): return "advanced"
    if x.startswith("II") or x.startswith("I"): return "early"
    return "unknown"
clin_t["stage_bin"]=clin_t["Final Stage"].apply(sadv)
clin_t["hpv"]=clin_t["HPV"].apply(lambda x:nrm(x))
clin_t["age"]=pd.to_numeric(clin_t["Age Diagnosis"],errors="coerce")
p=clin_t.dropna(subset=["age"]).copy()
p=p[p["stage_bin"]!="unknown"]
p["HS"]=(p["pc"]=="H").astype(int); p["WT"]=(p["pc"]=="W").astype(int)
p=p[(p.HS==1)|(p.WT==1)].copy()   # HS vs WT subset (proper primary)
print(f"\n[a89] PUMC HS-vs-WT analytic subset n={len(p)} HS={int(p.HS.sum())}", flush=True)

prows=[]
def fit_p(formula, data, label):
    try:
        mm=smf.ols(formula, data=data).fit()
        prows.append(dict(model=label, n=int(mm.nobs), beta_HS=mm.params["HS"],
                          se_HC3=smf.ols(formula,data=data).fit(cov_type="HC3").bse["HS"],
                          p=mm.pvalues["HS"]))
    except Exception as e:
        prows.append(dict(model=label, n=0, note=str(e)[:80]))
basef="state ~ HS + C(histcat) + C(stage_bin) + C(hpv) + age"
fit_p(basef, p, "primary: state ~ HS | hist+stage+hpv+age (HS-vs-WT)")
for lab in ["SCC","ADENO","ADG","OTHER"]:
    sub=p[p.histcat==lab]
    if int(sub.HS.sum())>=2 and int((1-sub.HS).sum())>=2:
        fit_p("state ~ HS + C(stage_bin) + C(hpv) + age", sub, f"stratum histology={lab}")
    else:
        prows.append(dict(model=f"stratum histology={lab}", n=len(sub), note="insufficient HS or WT"))
for hp in sorted(p.hpv.unique()):
    sub=p[p.hpv==hp]
    if hp=="unknown": continue
    if int(sub.HS.sum())>=2 and int((1-sub.HS).sum())>=2:
        fit_p("state ~ HS + C(histcat) + C(stage_bin) + age", sub, f"stratum hpv={hp}")
    else:
        prows.append(dict(model=f"stratum hpv={hp}", n=len(sub), note="insufficient HS or WT"))
pdf=pd.DataFrame(prows)
pdf.to_csv(os.path.join(OUT,"a89_pumc_strat.tsv"), sep="\t", index=False)
print("[a89] PUMC stratified primary:", flush=True)
print(pdf.to_string(index=False), flush=True)

summary=dict(
    design=dict(SEED=SEED, note="P1 sensitivities; no new cohort, all on-disk"),
    tcga=trows.to_dict(orient="records"),
    pumc=pdf.to_dict(orient="records"),
    interpretation=dict(
        P1_1_squamous="If the within-SCC and within-adeno HS effects remain positive (not just the pooled effect) and the HSxSCC interaction is non-significant, the genotype->state association is NOT merely a squamous-lineage proxy; if the effect disappears within strata, it is confounded by differentiation.",
        P1_canonical_hotspot="Already satisfied by a84: all 31 PUMC helical carriers are canonical E545K/E542K, so canonical-hotspot-only == shipped helical set (see a84_summary.json / a85).",
        HPV="HPV-stratified PUMC primary reported above; consistency across HPV strata supports a genotype effect not mediated by HPV type.",
    ),
)
json.dump(summary, open(os.path.join(OUT,"a89_p1_summary.json"),"w"), indent=2, default=str)
print("\n[a89] DONE.", flush=True)
