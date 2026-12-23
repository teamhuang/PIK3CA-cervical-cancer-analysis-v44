"""Exploratory TCGA-CDR PFI direction check. Freeze before execution."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
from pathlib import Path
import hashlib,json,requests
import numpy as np,pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from scipy.stats import norm

out=Path("revision_v39");out.mkdir(exist_ok=True)
src=out/"source";src.mkdir(exist_ok=True)
file=src/"TCGA-CDR-SupplementalTableS1.xlsx"
url="https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81"
if not file.exists():
    r=requests.get(url,timeout=120);r.raise_for_status();file.write_bytes(r.content)
md5=hashlib.md5(file.read_bytes()).hexdigest()
if md5!="a4591b2dcee39591f59e5e25a6ce75fa":raise ValueError("Unexpected GDC source checksum: "+md5)
cdr=pd.read_excel(file,sheet_name=0)
cdr=cdr[cdr.type.eq("CESC")].drop_duplicates("bcr_patient_barcode").set_index("bcr_patient_barcode")
tc=pd.read_csv("analysis/a25_hs14_state_scores.tsv",sep="\t")
genes=["SLC15A2","SLC51A","PIPOX","CXCL17","LNX1","VTCN1","MISP3","SSBP2","RNF183","MAB21L4","C5orf66-AS1","AL512274.1","AL390719.2"]
ref=tc.group.eq("WT_strict")
X=tc[["g_"+g for g in genes]].astype(float)
sg=np.array([1 if X.loc[tc.group.eq("HS"),"g_"+g].mean()>=X.loc[ref,"g_"+g].mean() else -1 for g in genes])
tc["score"]=(((X-X.loc[ref].mean())/X.loc[ref].std(ddof=1))*sg).mean(1)
tc["patient"]=tc.patient.astype(str).str[:12]
tc=tc.drop_duplicates("patient").set_index("patient")
d=tc[["score","age","stage","histology","hpv"]].join(cdr[["PFI","PFI.time"]],how="inner")
d=d.rename(columns={"PFI":"event","PFI.time":"time"})
d["age"]=pd.to_numeric(d.age,errors="coerce")
d["time"]=pd.to_numeric(d.time,errors="coerce")
d["event"]=pd.to_numeric(d.event,errors="coerce")
d=d.dropna().loc[lambda x:(x.time>0)&x.event.isin([0,1])]
d["score_z"]=(d.score-d.score.mean())/d.score.std(ddof=1)
# Category dummies preserve the source clinical strata.
Xc=pd.get_dummies(d[["score_z","age","stage","histology","hpv"]],columns=["stage","histology","hpv"],drop_first=True,dtype=float)
fit=Xc.assign(time=d.time,event=d.event).astype(float)
c=CoxPHFitter().fit(fit,duration_col="time",event_col="event")
s=c.summary.loc["score_z"]
ph=proportional_hazard_test(c,fit,time_transform="rank").summary.loc["score_z","p"]
result=dict(n=len(d),events=int(d.event.sum()),HR=float(s["exp(coef)"]),
    lo=float(s["exp(coef) lower 95%"]),hi=float(s["exp(coef) upper 95%"]),
    p=float(s["p"]),ph_test_p=float(ph),source=url,source_md5=md5,
    note="Exploratory TCGA-CDR PFI, continuous 13-gene score; adjusted age, stage, histology and HPV. Discovery-cohort score, not independent validation.")
(out/"tcga_pfi.json").write_text(json.dumps(result,indent=2),encoding="utf8")
print(result,flush=True)
