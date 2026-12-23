import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
out=Path('revision_v38');out.mkdir(exist_ok=True)
s=Path('rank_overlap_v37.py').read_text(encoding='utf8').replace('revision_v37','revision_v38').replace('range(1000)','range(5000)')
exec(compile(s,'rank_overlap_v38','exec'),{'__name__':'__main__'})
exec(open('crossomic_v37.py',encoding='utf8').read().split("panel=set(genes)")[0])
out=Path('revision_v38')
from scipy.linalg import eigh
import statsmodels.formula.api as smf
ZT=design(tm); ZP=design(pm); ht=tm.h.to_numpy(); hp=pm.h.to_numpy()
available=set(z['rna_genes']);excluded=set(genes)|{'OR7E14P'}
gg=[g for g in cnt.index if g in available and g not in excluded]
ri={str(g):i for i,g in enumerate(z['rna_genes'])};rc={str(s):i for i,s in enumerate(z['rna_cols'])}
T=cnt.loc[gg,tm.index].T.to_numpy()
P=np.log2(z['rna'][np.ix_([ri[g] for g in gg],[rc[s] for s in pm.index])].astype(float)+1).T
T=T-ZT@np.linalg.lstsq(ZT,T,rcond=None)[0];P=P-ZP@np.linalg.lstsq(ZP,P,rcond=None)[0]
T2=T*T
Tsum=T.sum(0);T2sum=T2.sum(0)
def select(h):
 a=h@T; b=h@T2; n=h.sum(); m=len(h)-n
 va=np.maximum((b-a*a/n)/(n-1),0); vb=np.maximum(((T2sum-b)-(Tsum-a)**2/m)/(m-1),0)
 tt=(a/n-(Tsum-a)/m)/np.sqrt(va/n+vb/m+1e-9)
 return np.flatnonzero(abs(tt)>=np.percentile(abs(tt),90))
def fit(ix,h):
 A=T[:,ix]; _,vec=eigh(A@A.T,subset_by_index=[len(A)-1,len(A)-1])
 v=A.T@vec[:,0];v=v/np.linalg.norm(v)
 if np.corrcoef(A@v,h)[0,1]<0:v=-v
 return P[:,ix]@v
def effect(sc):
 hr=hp-ZP@np.linalg.lstsq(ZP,hp,rcond=None)[0]
 return float((hr@sc)/(hr@hr)/sc.std(ddof=1))
ix=select(ht);sc=fit(ix,ht)
dd=pm.copy(); rows=[]
lf=pd.read_csv('analysis/a110_pumc_scores.tsv',sep='\t').set_index('sample').LF1
for name,values in [('HS13',dd.score),('LF1',lf.reindex(dd.index)),('panel-excluded PC1',pd.Series(sc,index=dd.index))]:
 dd['v']=values;fitm=smf.ols('v ~ h + age + C(stage) + C(histology) + C(hpv)',dd).fit(cov_type='HC3')
 sd=dd.v.std();lo,hi=fitm.conf_int().loc['h']
 rows.append(dict(score=name,n=int(fitm.nobs),beta_per_sd=fitm.params.h/sd,ci_lo=lo/sd,ci_hi=hi/sd,p=fitm.pvalues.h))
pd.DataFrame(rows).to_csv(out/'lf_same_scale.tsv',sep='\t',index=False)
_,vec=eigh(T@T.T,subset_by_index=[len(T)-1,len(T)-1])
v=T.T@vec[:,0];v/=np.linalg.norm(v)
if np.corrcoef(T@v,ht)[0,1]<0:v=-v
res=[dict(control='selected panel-excluded PC1',effect=effect(sc)),dict(control='all-gene PC1',effect=effect(P@v))]
rng=np.random.default_rng(20261226)
means=cnt.loc[gg,tm.index].mean(axis=1).to_numpy();var=cnt.loc[gg,tm.index].var(axis=1).to_numpy()
bins=(pd.qcut(means,10,labels=False,duplicates='drop')*10+pd.qcut(var,10,labels=False,duplicates='drop')).astype(int)
targets,counts=np.unique(bins[ix],return_counts=True)
pool={b:np.flatnonzero((bins==b)&~np.isin(np.arange(len(gg)),ix)) for b in np.unique(bins)}
for it in range(1000):
 used=set(); chosen=[]
 for b,n in zip(targets,counts):
  avail=np.array([j for j in pool[b] if j not in used],dtype=int)
  take=min(n,len(avail))
  pick=rng.choice(avail,take,replace=False);chosen.extend(pick);used.update(pick)
  if take<n:
   for other in sorted(pool,key=lambda x:abs(x-b)):
    cand=[j for j in pool[other] if j not in used];nmore=min(n-take,len(cand))
    if nmore:
     pick=rng.choice(cand,nmore,replace=False);chosen.extend(pick);used.update(pick);take+=nmore
    if take==n:break
 res.append(dict(control='matched random PC1',effect=effect(fit(np.array(chosen),ht))))
 if (it+1)%250==0:print('random PC',it+1,flush=True)
strat=(tm.hpv+'|'+tm.histology).to_numpy();groups=[np.flatnonzero(strat==s) for s in np.unique(strat)]
for it in range(1000):
 hh=ht.copy()
 for ii in groups:hh[ii]=rng.permutation(hh[ii])
 res.append(dict(control='permuted training labels',effect=effect(fit(select(hh),hh))))
 if (it+1)%250==0:print('training permutation',it+1,flush=True)
pd.DataFrame(res).to_csv(out/'lf_controls.tsv',sep='\t',index=False)
print(pd.DataFrame(res).groupby('control').effect.agg(['count','mean','min','max']),flush=True)
