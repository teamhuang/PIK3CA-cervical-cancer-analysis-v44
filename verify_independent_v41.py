import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
from pathlib import Path
import json
import numpy as np
import pandas as pd
import patsy
from scipy.stats import spearmanr

def hpv(s):
    s=str(s).upper()
    if "NEGATIVE" in s:return "negative"
    if ";" in s or "/" in s:return "coinfection"
    if "HPV16" in s:return "16"
    if "HPV18" in s:return "18"
    return "other"
def stage(s):
    import re
    if str(s).lower() in ("early","advanced","unknown"):return str(s).lower()
    m=re.search(r"(IV|III|II|I)",str(s).upper())
    return "advanced" if m and m.group(1) in ("III","IV") else "early" if m else "unknown"
def hist(s):
    s=str(s).upper()
    return "SCC" if ("SQUAM" in s and "ADENO" not in s) or s=="SCC" else "ADC" if "ADENO" in s or s=="ADC" else "other"
def design(d):
    d=d.copy()
    for c,f in [("stage",stage),("histology",hist),("hpv",hpv)]:d[c]=d[c].map(f)
    return np.asarray(patsy.dmatrix("1 + age + C(stage) + C(histology) + C(hpv)",d))
def project(X,Z):return X-Z@np.linalg.lstsq(Z,X,rcond=None)[0]
def effect(y,h,Z):
    hr=project(h,Z)
    return float(hr@y/(hr@hr)/np.std(y,ddof=1))
tc=pd.read_csv("analysis/a25_hs14_state_scores.tsv",sep="\t").set_index("sample")
tc=tc[tc.group.isin(["HS","WT_strict"])].copy()
pm=pd.read_csv("revision_v25/results/patient_level/PUMC_master.tsv",sep="\t")
pm=pm[pm.in_maf_ascertained_primary.astype(str).str.lower().eq("true")].set_index("sample")
cnt=pd.read_csv("analysis/tcga_cesc_rna_counts.tsv",sep="\t",index_col=0)
cnt=cnt.loc[:,cnt.notna().all(axis=0)]
cnt=np.log2(cnt.div(cnt.sum(axis=0),axis=1)*1e6+1).groupby(level=0).max()
tc=tc.loc[tc.index.intersection(cnt.columns)]
z=np.load("revision_v35/source/moesm6_cache.npz",allow_pickle=True)
rg=list(map(str,z["rna_genes"]));rc=list(map(str,z["rna_cols"]))
ri={g:i for i,g in enumerate(rg)};ci={s:i for i,s in enumerate(rc)}
panel={"SLC15A2","SLC51A","PIPOX","CXCL17","LNX1","VTCN1","MISP3","SSBP2","RNF183","MAB21L4","C5orf66-AS1","AL512274.1","AL390719.2","OR7E14P"}
genes=[g for g in cnt.index if g in ri and g not in panel]
zt=design(tc);zp=design(pm);ht=tc.group.eq("HS").to_numpy(float);hp=pm.group.eq("HS").to_numpy(float)
T=project(cnt.loc[genes,tc.index].to_numpy().T,zt)
a=T[ht==1];b=T[ht==0]
t=(a.mean(0)-b.mean(0))/np.sqrt(a.var(0,ddof=1)/len(a)+b.var(0,ddof=1)/len(b)+1e-9)
ix=np.flatnonzero(abs(t)>=np.percentile(abs(t),90))
A=T[:,ix]
_,u=np.linalg.eigh(A@A.T)
v=A.T@u[:,-1];v/=np.linalg.norm(v)
if np.corrcoef(A@v,ht)[0,1]<0:v=-v
sel=[genes[i] for i in ix]
P=np.log2(z["rna"][np.ix_([ri[g] for g in sel],[ci[s] for s in pm.index])].astype(float)+1).T
pc=effect(project(P,zp)@v,hp,zp)
tcstats=pd.read_csv("analysis/a98_pergene_effect.tsv",sep="\t").set_index("gene")
univ=[g for g in tcstats.index if g in ri and np.isfinite(tcstats.loc[g,"t_tcga"])]
X=np.log2(z["rna"][np.ix_([ri[g] for g in univ],[ci[s] for s in pm.index])].astype(float)+1).T
Y=project(X,zp);hr=project(hp,zp);den=hr@hr
cross=hr@Y;rss=np.maximum((Y*Y).sum(0)-cross**2/den,1e-12)
pt=cross/np.sqrt(den*rss/(len(pm)-np.linalg.matrix_rank(zp)-1))
tt=tcstats.loc[univ,"t_tcga"].to_numpy()
rho=float(spearmanr(tt,pt).statistic)
historical_rho=float(spearmanr(tt,tcstats.loc[univ,"t_pumc_s"].to_numpy()).statistic)
historical_up=len(set(np.argsort(tt)[-500:])&set(np.argsort(tcstats.loc[univ,"t_pumc_s"].to_numpy())[-500:]))
historical_down=len(set(np.argsort(tt)[:500])&set(np.argsort(tcstats.loc[univ,"t_pumc_s"].to_numpy())[:500]))
up=len(set(np.argsort(tt)[-500:])&set(np.argsort(pt)[-500:]))
down=len(set(np.argsort(tt)[:500])&set(np.argsort(pt)[:500]))
fixed=tcstats.loc[~tcstats.index.isin(panel)].sort_values("t_tcga")
chosen=list(fixed.head(200).index)+list(fixed.tail(200).index)
sign=dict(zip(chosen,[-1]*200+[1]*200))
proteins={}
for platform in ("tmt","dia"):
    pg=list(map(str,z[platform+"_genes"]));ps=list(map(str,z[platform+"_cols"]))
    ids=[s for s in pm.index if s in ps]
    M=pd.DataFrame(z[platform][np.ix_(range(len(pg)),[ps.index(s) for s in ids])].astype(float),index=pg,columns=ids)
    gs=[g for g in chosen if g in M.index and g in cnt.index and M.loc[g].notna().mean()>=.8 and M.loc[g].std()>0]
    M=M.loc[gs];M=M.sub(M.mean(1),axis=0).div(M.std(1),axis=0)
    score=M.mul([sign[g] for g in gs],axis=0).mean(0)
    dd=pm.loc[ids]
    legacy=dd.copy();legacy["stage"]="unknown"
    proteins[platform]={"effect":effect(score.to_numpy(),dd.group.eq("HS").to_numpy(float),design(dd)),
                        "legacy_no_stage_effect":effect(score.to_numpy(),dd.group.eq("HS").to_numpy(float),design(legacy)),
                        "genes":len(gs),"n":len(ids)}
controls=pd.read_csv("revision_v38/lf_controls.tsv",sep="\t")
null=controls.loc[controls.control.eq("permuted training labels"),"effect"].to_numpy()
spec=pd.read_csv("revision_v38/specifications.tsv",sep="\t")
sn=pd.read_csv("revision_v38/spec_null.tsv",sep="\t").to_numpy()
mx=np.max(abs(sn),axis=1)
ties={str(i):int(np.sum(mx>=abs(spec.iloc[i-1].t))) for i in (7,8,9)}
res={"pc1_sd":pc,"reconstructed_rank_rho":rho,"historical_rank_rho":historical_rho,
     "historical_top500":[historical_up,historical_down],"top500_up":up,"top500_down":down,"rank_genes":len(univ),
     "protein":proteins,"training_permutation_exceed":int(np.sum(null>=pc)),
     "training_permutation_p":float((1+np.sum(null>=pc))/(1+len(null))),
     "maxT_exceed_7_8_9":ties,"maxT_p_8":float((1+np.sum(mx>=abs(spec.iloc[7].t)))/(1+len(mx))),
     "note":"AI-authored independent numerical implementation using original matrices and metadata. Permutation p values use archived null draws. Human review remains outstanding."}
out=Path("revision_v41");out.mkdir(exist_ok=True)
(out/"numerical_audit.json").write_text(json.dumps(res,indent=2),encoding="utf8")
print(json.dumps(res,indent=2))
