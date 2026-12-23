import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json
from pathlib import Path
import numpy as np,pandas as pd,patsy
from scipy.stats import rankdata
exec(open('analyze_v37.py',encoding='utf8').read().split('results=[]')[0])
out=Path('revision_v37')
tm=tc.set_index('sample');tm=tm[tm.group.isin(['HS','WT_strict'])].copy()
cnt=pd.read_csv('analysis/tcga_cesc_rna_counts.tsv',sep='\t',index_col=0)
cnt=cnt.loc[:,cnt.notna().all(axis=0)];cnt=np.log2(cnt.div(cnt.sum(axis=0),axis=1)*1e6+1).groupby(level=0).max()
tm=tm.loc[tm.index.intersection(cnt.columns)].copy()
pm=master.copy()
for d in [tm,pm]:
 d['h']=d.group.eq('HS').astype(float);d['stage']=d.stage.map(stage);d['histology']=d.histology.map(hist);d['hpv']=d.hpv.map(hpv)
def design(d,comp=False):
 form='1 + age + C(stage) + C(histology) + C(hpv)'
 if comp:form+=' + Immune + Stromal + Epi'
 return np.asarray(patsy.dmatrix(form,d))
def coef(Y,h,Z):
 hr=h-Z@np.linalg.lstsq(Z,h,rcond=None)[0]
 return (hr@Y)/(hr@hr)
def rho(a,b):
 x=rankdata(a);y=rankdata(b);return float(np.corrcoef(x,y)[0,1])
z=np.load('revision_v35/source/moesm6_cache.npz',allow_pickle=True)
markers=[['PTPRC','CD2','CD3D','CD3E','CD8A','CD4','LCK','CSF1R','CD68','ITGAM','LCP1','IKZF1','CCL19','CD79A','HLA-A','HLA-B','HLA-C','B2M','GZMA','PRF1','TAP1'],
 ['COL1A1','COL1A2','COL3A1','ACTA2','TAGLN','THY1','VIM','FAP','LUM','DCN','POSTN','SPARC','FN1','MMP2'],
 ['EPCAM','CDH1','KRT5','KRT14','KRT6A','TP63','KRT7','KRT19']]
rg=list(map(str,z['rna_genes']));rc=list(map(str,z['rna_cols']))
for k,ms in enumerate(markers):
 gs=[g for g in ms if g in cnt.index and g in rg]
 a=cnt.loc[gs,tm.index];tm['mix'+str(k)]=((a.sub(a.mean(axis=1),axis=0)).div(a.std(axis=1).replace(0,np.nan),axis=0)).mean(axis=0)
 a=np.log2(z['rna'][np.ix_([rg.index(g) for g in gs],[rc.index(i) for i in pm.index])].astype(float)+1)
 pm['mix'+str(k)]=np.nanmean((a-np.nanmean(a,axis=1,keepdims=True))/np.nanstd(a,axis=1,keepdims=True),axis=0)
def mixdesign(d):
 return np.asarray(patsy.dmatrix('1 + age + C(stage) + C(histology) + C(hpv) + mix0 + mix1 + mix2',d))
panel=set(genes)|{'OR7E14P'};rng=np.random.default_rng(20261225);summary=[];nullrows=[]
for plat in ['tmt','dia']:
 gg=list(map(str,z[plat+'_genes']));cc=list(map(str,z[plat+'_cols']));ids=[s for s in pm.index if s in cc];d=pm.loc[ids].copy()
 mat=pd.DataFrame(z[plat][np.ix_(range(len(gg)),[cc.index(s) for s in ids])].astype(float),index=gg,columns=ids)
 # Complete detection gives a fixed common gene universe in every draw.
 gs=[g for g in mat.index if g in cnt.index and g not in panel and mat.loc[g].notna().all()]
 if len(gs)<50:raise ValueError(len(gs))
 Y=mat.loc[gs].T.to_numpy();T=cnt.loc[gs,tm.index].T.to_numpy()
 h=d.h.to_numpy();ht=tm.h.to_numpy();Z=design(d);ZT=design(tm)
 obs=rho(coef(T,ht,ZT),coef(Y,h,Z))
 comp=rho(coef(T,ht,ZT),coef(Y,h,design(d,True)))
 strata=(d.hpv+'|'+d.histology).to_numpy();ix=[np.flatnonzero(strata==s) for s in np.unique(strata)]
 null=[]
 for _ in range(1000):
  hh=h.copy()
  for ii in ix:hh[ii]=rng.permutation(hh[ii])
  if np.std(hh)>0:null.append(rho(coef(T,ht,ZT),coef(Y,hh,Z)))
 boot=[]
 for _ in range(500):
  a=np.concatenate([rng.choice(np.flatnonzero(ht==v),sum(ht==v)) for v in [0,1]])
  b=np.concatenate([rng.choice(np.flatnonzero(h==v),sum(h==v)) for v in [0,1]])
  boot.append(rho(coef(T[a],ht[a],ZT[a]),coef(Y[b],h[b],Z[b])))
 both=rho(coef(T,ht,mixdesign(tm)),coef(Y,h,mixdesign(d)))
 summary.append(dict(platform=plat.upper(),n_tcga=len(tm),n_pumc=len(d),genes=len(gs),rho=obs,ci_lo=np.quantile(boot,.025),ci_hi=np.quantile(boot,.975),bootstrap_mean=np.mean(boot),perm_p=(1+sum(x>=obs for x in null))/(1+len(null)),null_mean=np.mean(null),null_sd=np.std(null),composition_pumc_only=comp,composition_both=both,boot=500,perm=len(null)))
 nullrows.extend(dict(platform=plat.upper(),rho=x) for x in null)
pd.DataFrame(summary).to_csv(out/'crossomic_complete.tsv',sep='\t',index=False)
pd.DataFrame(nullrows).to_csv(out/'crossomic_null.tsv',sep='\t',index=False)
print(pd.DataFrame(summary).to_string(index=False))
