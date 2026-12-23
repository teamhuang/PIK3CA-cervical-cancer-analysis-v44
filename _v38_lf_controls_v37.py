import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
exec(open('crossomic_v37.py',encoding='utf8').read().split("panel=set(genes)")[0])
from scipy.linalg import eigh
ZT=design(tm);ZP=design(pm);ZPC=design(pm,True)
ht=tm.h.to_numpy();hp=pm.h.to_numpy()
available=set(z['rna_genes']);excluded=set(genes)|{'OR7E14P'}
gg=[g for g in cnt.index if g in available and g not in excluded]
ri={str(g):i for i,g in enumerate(z['rna_genes'])};rc={str(s):i for i,s in enumerate(z['rna_cols'])}
T=cnt.loc[gg,tm.index].T.to_numpy();P=np.log2(z['rna'][np.ix_([ri[g] for g in gg],[rc[s] for s in pm.index])].astype(float)+1).T
T=T-ZT@np.linalg.lstsq(ZT,T,rcond=None)[0];P=P-ZP@np.linalg.lstsq(ZP,P,rcond=None)[0]
def pc(A):
 val,vec=eigh(A@A.T,subset_by_index=[len(A)-1,len(A)-1]);v=A.T@vec[:,0]
 return v/np.linalg.norm(v)
def select(h):
 a=T[h==1];b=T[h==0];tt=(a.mean(0)-b.mean(0))/np.sqrt(a.var(0,ddof=1)/len(a)+b.var(0,ddof=1)/len(b)+1e-9)
 return np.flatnonzero(abs(tt)>=np.percentile(abs(tt),90))
def fit(ix,h):
 v=pc(T[:,ix]);v*=1 if np.corrcoef(T[:,ix]@v,h)[0,1]>=0 else -1
 sc=P[:,ix]@v
 return sc
def effect(sc,Z):
 hr=hp-Z@np.linalg.lstsq(Z,hp,rcond=None)[0];return float((hr@sc)/(hr@hr)/sc.std(ddof=1))
ix=select(ht);sc=fit(ix,ht)
import statsmodels.formula.api as smf
dd=pm.copy()
lf=pd.read_csv('analysis/a110_pumc_scores.tsv',sep='\t').set_index('sample').LF1
comparisons=[]
for name,values in [('HS13',dd.score),('LF1',lf.reindex(dd.index)),('panel-excluded PC1',pd.Series(sc,index=dd.index))]:
 dd['v']=values
 fitm=smf.ols('v ~ h + age + C(stage) + C(histology) + C(hpv)',dd).fit(cov_type='HC3')
 sd=dd.v.std();lo,hi=fitm.conf_int().loc['h']
 comparisons.append(dict(score=name,n=int(fitm.nobs),beta_per_sd=fitm.params.h/sd,ci_lo=lo/sd,ci_hi=hi/sd))
pd.DataFrame(comparisons).to_csv('revision_v38/lf_same_scale.tsv',sep='\t',index=False)
res=[dict(control='selected panel-excluded PC1',effect=effect(sc,ZP)),dict(control='selected plus composition',effect=effect(sc,ZPC))]
v=pc(T);v*=1 if np.corrcoef(T@v,ht)[0,1]>=0 else -1
res.append(dict(control='all-gene PC1',effect=effect(P@v,ZP)))
rng=np.random.default_rng(20261226)
# Match each selected gene to a random gene in expression and variance deciles.
mean=cnt.loc[gg,tm.index].mean(axis=1).to_numpy();var=cnt.loc[gg,tm.index].var(axis=1).to_numpy()
bins=pd.qcut(mean,10,labels=False,duplicates='drop')*10+pd.qcut(var,10,labels=False,duplicates='drop')
for b in range(1000):
 chosen=[]
 for i in ix:
  pool=np.flatnonzero(bins==bins[i]);pool=np.setdiff1d(pool,ix,assume_unique=False)
  if len(pool):chosen.append(rng.choice(pool))
 chosen=np.unique(chosen);v=pc(T[:,chosen]);v*=1 if np.corrcoef(T[:,chosen]@v,ht)[0,1]>=0 else -1
 res.append(dict(control='matched random PC1',effect=effect(P[:,chosen]@v,ZP)))
strat=(tm.hpv+'|'+tm.histology).to_numpy();groups=[np.flatnonzero(strat==s) for s in np.unique(strat)]
for b in range(1000):
 hh=ht.copy()
 for ii in groups:hh[ii]=rng.permutation(hh[ii])
 res.append(dict(control='permuted training labels',effect=effect(fit(select(hh),hh),ZP)))
pd.DataFrame(res).to_csv('revision_v38/lf_controls.tsv',sep='\t',index=False)
print(pd.DataFrame(res).groupby('control').effect.agg(['count','mean','min','max']))
