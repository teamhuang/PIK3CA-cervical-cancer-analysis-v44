from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.stats import t
out=Path("revision_v39");old=Path("revision_v38")
def read(p):return pd.read_csv(p,sep="\t")
spec=read(old/"specifications.tsv");null=read(old/"spec_null.tsv")
rows=[]
for i in [7,8]:
    a=spec.iloc[i];x=null[f"spec_{i+1}"];se=a.beta_per_sd/a.t
    rows.append(dict(spec=int(a.spec),beta=a.beta_per_sd,lo=a.beta_per_sd-1.96*se,
        hi=a.beta_per_sd+1.96*se,p_single=(1+(abs(x)>=abs(a.t)).sum())/(len(x)+1),
        p_maxT=a.p_maxT,B=len(x),score=a.score,covariates=a.covariates))
pd.DataFrame(rows).to_csv(out/"primary_inference.tsv",sep="\t",index=False)
# Modified Hartung–Knapp avoids a spuriously narrower interval when Q < k-1.
meta=read(out/"meta_sensitivity.tsv")
for i,r in meta.iterrows():
    a=read(out/("pc_transfer.tsv" if i==0 else "panel_transfer.tsv"))
    v=a.se.to_numpy()**2;b=a.beta.to_numpy();tau=r.tau2;k=len(b)
    w=1/(v+tau);mu=w@b/w.sum();q=w@((b-mu)**2)
    se=np.sqrt(max(1,q/(k-1))/w.sum());m=t.ppf(.975,k-1)*se
    meta.loc[i,"modified_hk_lo"]=mu-m;meta.loc[i,"modified_hk_hi"]=mu+m
meta.to_csv(out/"meta_sensitivity.tsv",sep="\t",index=False)
tc=read("analysis/a25_hs14_state_scores.tsv")
tb=read("analysis/a119_tcga_apobec_tmb.tsv").set_index("case").tmb
tc=tc[tc.group.isin(["HS","WT_strict"])].copy();tc["tmb"]=tc.patient.map(tb)
rows=[]
for group,d in tc.groupby("group"):
    v=d.tmb.dropna()
    rows.append(dict(group=group,variable="TMB count",category="Median (IQR)",n=len(v),value=f"{v.median():.0f} ({v.quantile(.25):.0f}–{v.quantile(.75):.0f})"))
    for var in ["histology","hpv"]:
        for cat,n in d[var].fillna("unknown").value_counts().items():
            rows.append(dict(group=group,variable=var,category=cat,n=n,value=f"{n} ({100*n/len(d):.1f}%)"))
pd.DataFrame(rows).to_csv(out/"tcga_baseline.tsv",sep="\t",index=False)
hall=json.loads(Path("analysis/a100_summary.json").read_text(encoding="utf8"))
hallout=dict(hallmark=hall["gsea_nes"],modules=hall["independent_modules"],pairs=hall["modules"]["matched_pairs"],
    definition="Discrete replication requires concordant signs and |t| > 2.5 in both matched modules.")
hallout["replicated"]=int(((lambda a:(a.t_tcga.abs()>2.5)&(a.t_pumc.abs()>2.5)&(a.t_tcga*a.t_pumc>0))(read("analysis/a100_module_pairs.tsv"))).sum())
(out/"higher_order.json").write_text(json.dumps(hallout,indent=2),encoding="utf8")
pc=read(old/"protein_controls.tsv")
pc["observed_minus_random_mean"]=pc.effect_per_sd-pc.random_mean
pc.to_csv(out/"protein_null_summary.tsv",sep="\t",index=False)
print(pd.DataFrame(rows).to_string(index=False));print(meta.to_string(index=False))
