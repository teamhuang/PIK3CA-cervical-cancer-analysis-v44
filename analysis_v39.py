"""Exploratory v39 analyses. Freeze and hash this file before execution."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import io, json, zipfile
import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy.linalg import eigh
from scipy.stats import rankdata, norm, t as student
from statsmodels.stats.multitest import multipletests

out=Path("revision_v39"); out.mkdir(exist_ok=True)
# Reuse the historical data assembly without running its downstream analyses.
exec(open("crossomic_v37.py",encoding="utf8").read().split("panel=set(genes)")[0])
out=Path("revision_v39");out.mkdir(exist_ok=True)
rng=np.random.default_rng(20261228)
B=5000
base="1 + age + C(stage) + C(histology) + C(hpv)"
def Zmat(d,formula=base):
    return np.asarray(patsy.dmatrix(formula,d,return_type="dataframe"))
def residual(a,Z):
    return a-Z@(np.linalg.pinv(Z)@a)
def groups_for(d,cols):
    labels=d[cols].astype(str).agg("|".join,axis=1).to_numpy()
    return [np.flatnonzero(labels==s) for s in np.unique(labels)]
def shuffle(h,groups):
    x=h.copy()
    for ix in groups:x[ix]=rng.permutation(x[ix])
    return x
def hc(y,d,formula=base):
    dd=d.copy();dd["y"]=y
    f=smf.ols("y ~ h + "+formula,dd).fit(cov_type="HC3")
    sd=np.std(y,ddof=1); b=float(f.params["h"]/sd);se=float(f.bse["h"]/sd)
    return dict(n=len(dd),n_hs=int(dd.h.sum()),beta=b,se=se,lo=b-1.96*se,hi=b+1.96*se,p_hc3=float(2*norm.sf(abs(b/se))),t=b/se)
def score_perm(y,d,formula=base,strata=("hpv","histology")):
    result=hc(y,d,formula); Z=Zmat(d,formula); q=np.linalg.pinv(Z)
    yr=residual(y,Z); h=d.h.to_numpy(float); groups=groups_for(d,list(strata))
    def stat(hh):
        hr=hh-Z@(q@hh);den=hr@hr
        if den<1e-9:return np.nan
        b=hr@yr/den;e=yr-b*hr
        lev=np.sum(Z*q.T,axis=1)+hr**2/den
        se=np.sqrt(np.sum((hr*e/np.maximum(1-lev,1e-8))**2))/den
        return b/se if se>0 else np.nan
    null=np.array([stat(shuffle(h,groups)) for _ in range(B)])
    null=null[np.isfinite(null)]
    result.update(B=len(null),p_perm=(1+np.sum(abs(null)>=abs(result["t"])))/(1+len(null)),
                  strata=len(groups),mixed=sum(len(set(h[ix]))>1 for ix in groups))
    return result

# Reconstruct the v38 TCGA-only panel-excluded PC, using the original universe.
ZT=Zmat(tm); ZP=Zmat(pm)
rg=list(map(str,z["rna_genes"]));rc=list(map(str,z["rna_cols"]))
excluded=set(genes)|{"OR7E14P"}
rgset=set(rg)
gg=[g for g in cnt.index if g in rgset and g not in excluded]
ri={g:i for i,g in enumerate(rg)};ci={s:i for i,s in enumerate(rc)}
T=residual(cnt.loc[gg,tm.index].T.to_numpy(),ZT)
ht=tm.h.to_numpy();a=ht@T;n=ht.sum();m=len(ht)-n
v1=np.maximum(((ht@(T*T))-a*a/n)/(n-1),0)
v0=np.maximum((((T*T).sum(0)-ht@(T*T))-((T.sum(0)-a)**2/m))/(m-1),0)
tt=(a/n-(T.sum(0)-a)/m)/np.sqrt(v1/n+v0/m+1e-9)
ix=np.flatnonzero(abs(tt)>=np.percentile(abs(tt),90))
A=T[:,ix];_,vec=eigh(A@A.T,subset_by_index=[len(A)-1,len(A)-1])
loading=A.T@vec[:,0];loading/=np.linalg.norm(loading)
if np.corrcoef(A@loading,ht)[0,1]<0:loading=-loading
weights=pd.Series(loading,index=[gg[i] for i in ix])
del T,A

# CN-CC expression and the published Ojesina log2(FPKM) matrix.
with open("external_validation/chinese_cc_mocc/mRNA_FPKM_tumor_pair.txt",encoding="utf8") as f:
    cnids=f.readline().rstrip("\n").split("\t")
    cnraw=pd.read_csv(f,sep="\t",header=None,index_col=0,low_memory=False)
cnraw.columns=cnids
cnraw=cnraw[~cnraw.index.duplicated(keep="first")].apply(pd.to_numeric,errors="coerce")
cnraw=np.log2(cnraw.clip(lower=0)+1)
cn=cg.dropna(subset=["age"]).copy()
cn["h"]=cn.HS.astype(float);cn["stage"]=cn.stage.map(stage)
cn["histology"]=cn.histology.map(hist);cn["hpv"]=cn.hpv.map(hpv)
cn=cn.loc[cn.index.intersection(cnraw.columns)]

p=Path("revision_v38/ojesina")
book=__import__("openpyxl").load_workbook(next(p.glob("*MOESM28*")),read_only=True,data_only=True)
rows=list(book.active.values);meta=pd.DataFrame(rows[1:],columns=rows[0]).dropna(subset=["Individual_id"]).set_index("Individual_id")
meta=meta[meta["RNASeq done"].astype(str).str.lower().eq("yes")].copy()
def genotype(v):
    if v is None or str(v).strip() in ("","None","NA"):return "WT"
    if any(s in str(v) for s in ("E542K","E545K")):return "HS"
    return "OTHER"
meta["group"]=meta.PIK3CA.map(genotype)
zf=zipfile.ZipFile(next(p.glob("*.zip")))
book=__import__("openpyxl").load_workbook(io.BytesIO(zf.read(zf.namelist()[0])),read_only=True,data_only=True)
it=book["Gene Expression and CN values"].values
hdr=next(it);oids=list(hdr[2:])
og={}
for row in it:
    if row[1]=="Exp" and row[0] not in og:og[row[0]]=row[2:]
oraw=pd.DataFrame.from_dict(og,orient="index",columns=oids).apply(pd.to_numeric,errors="coerce")
oj=meta.loc[meta.index.intersection(oraw.columns)].copy()
oj=oj[oj.group.isin(["HS","WT"])]
oj["age"]=pd.to_numeric(oj.Age,errors="coerce")
oj["histology"]=oj.Histology.map(hist);oj["h"]=oj.group.eq("HS").astype(float)
oj=oj.dropna(subset=["age"])
pm=pm.copy()
# Common gene availability is determined without testing external effects.
tcg=pd.read_csv("analysis/a98_pergene_effect.tsv",sep="\t").set_index("gene")
valid_tc=set(tcg.index[np.isfinite(tcg.t_tcga)])
shared=[g for g in gg if g in valid_tc and g in cnraw.index and g in oraw.index
        and cnraw.loc[g,cn.index].notna().all() and oraw.loc[g,oj.index].notna().all()]
pcgenes=[g for g in weights.index if g in set(shared)]
w=weights.loc[pcgenes].to_numpy();mass=float(w@w);w=w/np.linalg.norm(w)
pd.DataFrame({"gene":pcgenes,"loading":w}).to_csv(out/"frozen_common_loadings.tsv",sep="\t",index=False)
pd.DataFrame({"gene":shared}).to_csv(out/"shared_gene_universe.tsv",sep="\t",index=False)
cohorts={
    "PUMC":(pm,pd.DataFrame(np.log2(z["rna"][np.ix_([ri[g] for g in shared],[ci[s] for s in pm.index])].astype(float)+1).T,index=pm.index,columns=shared),base,["hpv","histology"]),
    "CN-CC":(cn,cnraw.loc[shared,cn.index].T,base,["hpv","histology"]),
    "Ojesina":(oj,oraw.loc[shared,oj.index].T,"1 + age + C(histology)",["histology"]),
}
pcrows=[];rankrows=[];sens=[]
tcstats=pd.read_csv("analysis/a98_pergene_effect.tsv",sep="\t").set_index("gene").loc[shared,"t_tcga"].to_numpy()
tc_rank=rankdata(tcstats);tc_rank=(tc_rank-tc_rank.mean())/np.linalg.norm(tc_rank-tc_rank.mean())
up=set(np.argsort(tcstats)[-500:]);down=set(np.argsort(tcstats)[:500])
def ranktest(Y,d,formula,strata,label):
    Z=Zmat(d,formula); R=residual(Y,Z);ss=(R*R).sum(0)
    h=d.h.to_numpy(float);groups=groups_for(d,strata);df=len(h)-np.linalg.matrix_rank(Z)-1
    def ts(H):
        HR=residual(H.T,Z).T;den=(HR*HR).sum(1)
        cr=HR@R
        return cr/np.sqrt(np.maximum(den[:,None]*(ss[None,:]-cr*cr/den[:,None])/df,1e-12))
    obs=ts(h[None,:])[0];r=rankdata(obs);rho=float(((r-r.mean())/np.linalg.norm(r-r.mean()))@tc_rank)
    ou=len(up.intersection(np.argpartition(obs,-500)[-500:]));od=len(down.intersection(np.argpartition(obs,499)[:500]))
    exceed=np.zeros(3,dtype=int);sums=np.zeros(3);valid=0
    for start in range(0,B,32):
        H=np.array([shuffle(h,groups) for _ in range(min(32,B-start))])
        H=residual(H.T,Z).T;ok=(H*H).sum(1)>1e-8
        # H already residualised, ts repeats projection harmlessly.
        if not ok.any():continue
        tsb=ts(H[ok]);rr=rankdata(tsb,axis=1);rr-=rr.mean(1,keepdims=True)
        rh=(rr@tc_rank)/np.linalg.norm(rr,axis=1)
        us=np.array([len(up.intersection(np.argpartition(v,-500)[-500:])) for v in tsb])
        ds=np.array([len(down.intersection(np.argpartition(v,499)[:500])) for v in tsb])
        vals=np.column_stack([rh,us,ds]);exceed+=(vals>=np.array([rho,ou,od])).sum(0)
        sums+=vals.sum(0);valid+=len(vals)
    ps=(1+exceed)/(1+valid);adj=multipletests(ps,method="holm")[1]
    return [dict(analysis=label,metric=k,observed=v,null_mean=float(s/valid),p=float(p),holm=float(a),B=valid,genes=len(shared))
            for k,v,s,p,a in zip(["rho","top500","bottom500"],[rho,ou,od],sums,ps,adj)]
for name,(d,Y,formula,strata) in cohorts.items():
    Z=Zmat(d,formula);score=residual(Y[pcgenes].to_numpy(),Z)@w
    row=score_perm(score,d,formula,strata);row.update(cohort=name,analysis="common frozen PC")
    pcrows.append(row)
    rankrows.extend(ranktest(Y.to_numpy(),d,formula,strata,name))
    print(name,"PC",row["beta"],row["p_perm"],flush=True)
    if name=="PUMC":pumc_pc=score

# Three-cohort fixed and random effects, conditional on unverified independence.
def meta_calc(rows,label):
    b=np.array([r["beta"] for r in rows]);v=np.array([r["se"]**2 for r in rows]);k=len(b)
    def Q(tau):
        ww=1/(v+tau);mu=ww@b/ww.sum()
        return float(ww@((b-mu)**2))
    from scipy.optimize import brentq
    tau=0 if Q(0)<=k-1 else brentq(lambda t:Q(t)-(k-1),0,1e5)
    ww=1/v;mu=ww@b/ww.sum();se=1/np.sqrt(ww.sum())
    wr=1/(v+tau);mr=wr@b/wr.sum();sr=np.sqrt(Q(tau)/(k-1)/wr.sum())
    return dict(analysis=label,k=k,fixed=mu,fixed_lo=mu-1.96*se,fixed_hi=mu+1.96*se,
                fixed_p=2*norm.sf(abs(mu/se)),random=mr,hk_lo=mr-student.ppf(.975,k-1)*sr,
                hk_hi=mr+student.ppf(.975,k-1)*sr,tau2=tau,Q=Q(0),I2=max(0,(Q(0)-(k-1))/Q(0)) if Q(0)>0 else 0)
metas=[meta_calc(pcrows,"common frozen PC")]
# Seven Ojesina panel genes intersect only five available in all three cohorts.
panelcommon=[g for g in genes if g in cnraw.index and g in oraw.index and g in rg]
panelrows=[]
for name,(d,Y,formula,strata) in cohorts.items():
    if name=="PUMC":
        xx=pd.DataFrame(np.log2(z["rna"][np.ix_([ri[g] for g in panelcommon],[ci[s] for s in d.index])].astype(float)+1).T,index=d.index,columns=panelcommon)
    elif name=="CN-CC":xx=cnraw.loc[panelcommon,d.index].T
    else:xx=oraw.loc[panelcommon,d.index].T
    ref=xx.loc[d.h.eq(0)]
    sc=(((xx-ref.mean())/ref.std(ddof=1))*np.array([dirs[g] for g in panelcommon])).mean(1).to_numpy()
    r=hc(sc,d,formula);r.update(cohort=name,genes=len(panelcommon));panelrows.append(r)
metas.append(meta_calc(panelrows,"shared panel sensitivity"))
pd.DataFrame(pcrows).to_csv(out/"pc_transfer.tsv",sep="\t",index=False)
pd.DataFrame(rankrows).to_csv(out/"genome_transfer.tsv",sep="\t",index=False)
pd.DataFrame(panelrows).to_csv(out/"panel_transfer.tsv",sep="\t",index=False)
pd.DataFrame(metas).to_csv(out/"meta_sensitivity.tsv",sep="\t",index=False)
(out/"projection_details.json").write_text(json.dumps(dict(shared_genes=len(shared),original_selected=len(weights),
    common_selected=len(pcgenes),retained_squared_loading=mass,panel_common=panelcommon,
    note="TCGA v38 PC loadings restricted to the common observed universe and renormalised. External covariate residualisation is cohort-specific. Independence unverified; meta assumes independence."),indent=2),encoding="utf8")

# Patient-level TMB and composition sensitivity on the common PUMC frame.
tb=pd.read_csv("analysis/a119_pumc_tmb.tsv",sep="\t").set_index("Tumor_Sample_Barcode").tmb
d=pm.copy();d["tmb"]=d.index.map(tb);d=d.dropna(subset=["tmb"])
d["tmb_z"]=(d.tmb-d.tmb.mean())/d.tmb.std()
d["tmb_bin"]=pd.qcut(d.tmb,3,labels=False,duplicates="drop").astype(str)
original=residual(np.log2(z["rna"][np.ix_([ri[g] for g in weights.index],[ci[s] for s in pm.index])].astype(float)+1).T,ZP)@weights.to_numpy()
sc=pd.Series(original,index=pm.index).reindex(d.index)
sens.append(dict(analysis="PC TMB adjusted",**score_perm(sc.to_numpy(),d,base+" + tmb_z",["hpv","tmb_bin"])))
sens.append(dict(analysis="PC composition adjusted",**hc(sc.to_numpy(),d,base+" + Immune + Stromal + Epi")))
sens.append(dict(analysis="PC clinical same frame",**hc(sc.to_numpy(),d,base)))
tcscore=residual(cnt.loc[weights.index,tm.index].T.to_numpy(),ZT)@weights.to_numpy()
td=tm.copy()
td["Immune"]=td.mix0;td["Stromal"]=td.mix1;td["Epi"]=td.mix2
sens.append(dict(analysis="TCGA PC clinical",**hc(tcscore,td,base)))
sens.append(dict(analysis="TCGA PC composition adjusted",**hc(tcscore,td,base+" + Immune + Stromal + Epi")))
sub=d[d.hpv.eq("16")].copy()
if sub.h.nunique()==2 and len(sub)>12:
    sens.append(dict(analysis="PC HPV16 TMB",**score_perm(sc.loc[sub.index].to_numpy(),sub,base+" + tmb_z",["tmb_bin"])))
for name,dd in [("PUMC TMB",d),("PUMC HPV16 TMB",sub)]:
    if dd.h.nunique()==2 and len(dd)>12:
        rr=ranktest(cohorts["PUMC"][1].loc[dd.index,shared].to_numpy(),dd,base+" + tmb_z",
                    ["hpv","tmb_bin"],name)
        rankrows.extend(rr)

# Protein projections use the historical 400 TCGA genes with platform detection filters.
tcg=pd.read_csv("analysis/a98_pergene_effect.tsv",sep="\t").set_index("gene")
fixed=tcg.loc[~tcg.index.isin(excluded)].sort_values("t_tcga")
chosen=list(fixed.head(200).index)+list(fixed.tail(200).index)
sign=pd.Series(np.r_[-np.ones(200),np.ones(200)],index=chosen)
protein_scores={};protein_rows=[];loo_rows=[]
for platform in ["tmt","dia"]:
    pg=list(map(str,z[platform+"_genes"]));ps=list(map(str,z[platform+"_cols"]))
    ids=[s for s in d.index if s in ps];dd=d.loc[ids].copy()
    mat=pd.DataFrame(z[platform][np.ix_(range(len(pg)),[ps.index(s) for s in ids])].astype(float),index=pg,columns=ids)
    # Preserve the v38 detection universe before restricting to TMB-complete patients.
    allids=[s for s in pm.index if s in ps]
    full=pd.DataFrame(z[platform][np.ix_(range(len(pg)),[ps.index(s) for s in allids])].astype(float),index=pg,columns=allids)
    selected=[g for g in chosen if g in full.index and g in cnt.index and full.loc[g].notna().mean()>=.8 and full.loc[g].std()>0]
    X=full.loc[selected];X=(X-X.mean(axis=1).to_numpy()[:,None])/X.std(axis=1).to_numpy()[:,None]
    X=X.mul(sign.loc[selected].to_numpy(),axis=0).loc[:,ids]
    score=X.mean(axis=0);protein_scores[platform]=score
    protein_rows.append(dict(analysis=platform+" TMB",**score_perm(score.to_numpy(),dd,base+" + tmb_z",["hpv","tmb_bin"])))
    protein_rows.append(dict(analysis=platform+" composition",**hc(score.to_numpy(),dd,base+" + Immune + Stromal + Epi")))
    ss=dd[dd.hpv.eq("16")]
    if ss.h.nunique()==2 and len(ss)>12:
        protein_rows.append(dict(analysis=platform+" HPV16 TMB",**score_perm(score.loc[ss.index].to_numpy(),ss,base+" + tmb_z",["tmb_bin"])))
    # Gene contributions to the adjusted score contrast; removal is explicitly outcome-guided.
    Z=Zmat(dd);hr=residual(dd.h.to_numpy(float),Z);den=hr@hr
    contrib=(X.fillna(X.mean(axis=1).to_dict(),axis=0).to_numpy()@hr)/den
    top=np.argsort(abs(contrib))[-10:];keep=np.ones(len(selected),bool);keep[top]=False
    reduced=X.iloc[keep].mean(axis=0)
    protein_rows.append(dict(analysis=platform+" remove top 10",**hc(reduced.to_numpy(),dd)))
    for i,g in enumerate(selected):
        rem=X.drop(index=g).mean(axis=0)
        r=hc(rem.to_numpy(),dd);loo_rows.append(dict(platform=platform,gene=g,contribution=contrib[i],
            top10=bool(i in top),beta=r["beta"]))
    # RNA uses exactly the platform-selected genes and patients.
    rix=[ri[g] for g in selected if g in ri]
    keepgenes=[g for g in selected if g in ri]
    rx=np.log2(z["rna"][np.ix_(rix,[ci[s] for s in ids])].astype(float)+1)
    rx=(rx-rx.mean(1,keepdims=True))/np.maximum(rx.std(1,ddof=1,keepdims=True),1e-8)
    rs=(rx*sign.loc[keepgenes].to_numpy()[:,None]).mean(0)
    protein_rows.append(dict(analysis=platform+" matched RNA",**hc(rs,dd)))
    protein_rows.append(dict(analysis=platform+" matched protein",**hc(score.to_numpy(),dd)))
commonids=protein_scores["tmt"].index.intersection(protein_scores["dia"].index)
pooled=pd.concat([(s-s.mean())/s.std() for s in protein_scores.values()],axis=1).loc[commonids].mean(axis=1)
dd=d.loc[commonids]
protein_rows.append(dict(analysis="paired platform mean TMB",**score_perm(pooled.to_numpy(),dd,base+" + tmb_z",["hpv","tmb_bin"])))
protein_rows.append(dict(analysis="paired platform mean composition",**hc(pooled.to_numpy(),dd,base+" + Immune + Stromal + Epi")))
pd.DataFrame(protein_rows).to_csv(out/"protein_sensitivity.tsv",sep="\t",index=False)
pd.DataFrame(loo_rows).to_csv(out/"protein_leave_one_out.tsv",sep="\t",index=False)
pd.DataFrame(sens).to_csv(out/"patient_sensitivity.tsv",sep="\t",index=False)
pd.DataFrame(rankrows).to_csv(out/"genome_transfer.tsv",sep="\t",index=False)
print("Completed v39",flush=True)
