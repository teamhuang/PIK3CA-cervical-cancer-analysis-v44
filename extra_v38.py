import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
exec(open('crossomic_v37.py',encoding='utf8').read().split("panel=set(genes)")[0])
from scipy.stats import norm, rankdata
from pathlib import Path
out=Path('revision_v38'); out.mkdir(exist_ok=True)
rng=np.random.default_rng(20261227)
panel=set(genes)|{'OR7E14P'}
def perm_indices(d):
 st=(d.hpv.astype(str)+'|'+d.histology.astype(str)).to_numpy()
 return [np.flatnonzero(st==s) for s in np.unique(st)]
def shuf(h,groups):
 hh=h.copy()
 for ix in groups: hh[ix]=rng.permutation(hh[ix])
 return hh
def beta_t(y,h,Z):
 q=np.linalg.pinv(Z); hr=h-Z@(q@h); den=hr@hr
 if den<1e-9: return np.nan,np.nan
 yr=y-Z@(q@y); b=hr@yr/den; e=yr-b*hr
 # HC3 leverage includes covariates and exposure
 lev=np.sum(Z*q.T,axis=1)+hr**2/den
 se=np.sqrt(np.sum((hr*e/np.maximum(1-lev,1e-8))**2))/den
 return b,b/se if se>0 else np.nan
tcg=pd.read_csv('analysis/a98_pergene_effect.tsv',sep='\t').set_index('gene')
fixed=tcg.loc[~tcg.index.isin(panel)].sort_values('t_tcga')
chosen0=list(fixed.head(200).index)+list(fixed.tail(200).index)
signs=pd.Series(np.r_[-np.ones(200),np.ones(200)],index=chosen0)
ct=cnt.loc[:,tm.index]; means=ct.mean(axis=1); vars_=ct.var(axis=1)
rows=[]; draws=[]
for plat in ['tmt','dia']:
 gg=list(map(str,z[plat+'_genes'])); cc=list(map(str,z[plat+'_cols']))
 ids=[s for s in pm.index if s in cc]; d=pm.loc[ids]; h=d.h.to_numpy()
 mat=pd.DataFrame(z[plat][np.ix_(range(len(gg)),[cc.index(s) for s in ids])].astype(float),index=gg,columns=ids)
 valid=[g for g in gg if g in ct.index and g not in panel and mat.loc[g].notna().mean()>=.8 and mat.loc[g].std()>0]
 selected=[g for g in chosen0 if g in valid]
 # Match within the measured universe on TCGA mean and variance deciles and platform detection quintiles.
 m=pd.qcut(means.loc[valid],10,labels=False,duplicates='drop').to_numpy()
 v=pd.qcut(vars_.loc[valid],10,labels=False,duplicates='drop').to_numpy()
 det=mat.loc[valid].notna().mean(axis=1).to_numpy()
 dt=pd.qcut(pd.Series(det).rank(method='average'),5,labels=False,duplicates='drop').fillna(0).to_numpy()
 bins=np.column_stack([m,v,dt]); index={g:i for i,g in enumerate(valid)}
 X=mat.loc[valid].to_numpy(); X=(X-np.nanmean(X,axis=1,keepdims=True))/np.nanstd(X,axis=1,ddof=1,keepdims=True)
 Z=design(d); q=np.linalg.pinv(Z); yrank=None
 def getscore(ii,sg):
  a=X[ii]*np.asarray(sg)[:,None]; n=np.isfinite(a).sum(axis=0)
  return np.where(n>=.8*len(ii),np.nanmean(a,axis=0),np.nan)
 obs=getscore([index[g] for g in selected],signs.loc[selected])
 ok=np.isfinite(obs); d=d.iloc[np.flatnonzero(ok)]; h=h[ok]; Z=Z[ok]; obs=obs[ok]; groups=perm_indices(d)
 b,t=beta_t(obs,h,Z); b=b/obs.std(ddof=1)
 excluded={index[g] for g in selected}
 targets=[tuple(bins[index[g]]) for g in selected]
 target_positions={t:np.array([i for i,x in enumerate(targets) if x==t]) for t in set(targets)}
 pools={}
 for target in target_positions:
  dist=np.sum(abs(bins-np.array(target)),axis=1)
  pools[target]=np.array([j for j in np.argsort(dist,kind='stable') if j not in excluded])
 null=[]
 it=0
 while len(null)<1000 and it<5000:
  it+=1
  used=set(); ix=np.empty(len(selected),dtype=int)
  for target,pos in target_positions.items():
   pool=pools[target]; avail=np.array([j for j in pool[:max(100,len(selected))] if j not in used])
   dist=np.sum(abs(bins[avail]-target),axis=1); selected_ix=[]
   for v in np.unique(dist):
    candidate=avail[dist==v];take=min(len(pos)-len(selected_ix),len(candidate))
    selected_ix.extend(rng.choice(candidate,take,replace=False))
    if len(selected_ix)==len(pos):break
   if len(selected_ix)!=len(pos):raise RuntimeError('insufficient matching pool')
   ix[pos]=selected_ix;used.update(selected_ix)
  sc=getscore(ix,signs.loc[selected])[ok]
  if not np.isfinite(sc).all(): continue
  bb,_=beta_t(sc,h,Z); val=bb/sc.std(ddof=1);null.append(val)
  draws.append(dict(platform=plat,kind='matched_gene_set',draw=it,effect=val))
 pn=[]
 for it in range(5000):
  hh=shuf(h,groups); _,tt=beta_t(obs,hh,Z)
  if np.isfinite(tt):pn.append(tt)
  draws.append(dict(platform=plat,kind='stratified_label_t',draw=it,effect=tt))
 rows.append(dict(platform=plat,n=len(h),genes=len(selected),effect_per_sd=b,observed_t=t,random_sets=len(null),random_mean=np.mean(null),random_q025=np.quantile(null,.025),random_q975=np.quantile(null,.975),random_p=(1+sum(x>=b for x in null))/(1+len(null)),label_B=len(pn),label_p=(1+sum(abs(x)>=abs(t) for x in pn))/(1+len(pn))))
pd.DataFrame(rows).to_csv(out/'protein_controls.tsv',sep='\t',index=False)
pd.DataFrame(draws).to_csv(out/'protein_control_draws.tsv',sep='\t',index=False)
print(pd.DataFrame(rows).to_string(index=False),flush=True)
# Harmonised post-hoc specification family on one TMB-complete frame.
d=pm.copy(); d['tmb']=d.index.map(pd.read_csv('analysis/a119_pumc_tmb.tsv',sep='\t').set_index('Tumor_Sample_Barcode').tmb)
d=d.dropna(subset=['tmb','age']); h=d.h.to_numpy(); groups=perm_indices(d)
rg=list(map(str,z['rna_genes'])); rc=list(map(str,z['rna_cols']))
gs=[g for g in genes if g in rg]
X=np.log2(z['rna'][np.ix_([rg.index(g) for g in gs],[rc.index(s) for s in d.index])].astype(float)+1).T
sg=np.array([dirs[g] for g in gs])
tcmean=tc.loc[tc.group.eq('WT_strict'),['g_'+g for g in gs]].mean().to_numpy()
tcsd=tc.loc[tc.group.eq('WT_strict'),['g_'+g for g in gs]].std().to_numpy()
forms=['1','1 + age','1 + C(stage)','1 + C(histology)','1 + C(hpv)',
 '1 + age + C(stage)','1 + age + C(histology) + C(hpv)',
 '1 + age + C(stage) + C(histology) + C(hpv)',
 '1 + age + C(stage) + C(histology) + C(hpv) + tmb',
 '1 + age + C(stage) + C(histology) + C(hpv) + Immune + Stromal + Epi',
 '1 + age + C(stage) + C(histology) + C(hpv)']
Zs=[np.asarray(patsy.dmatrix(f,d)) for f in forms]
def score(hh,j):
 if j==9: return np.mean(rankdata(X,axis=0)/len(X)*sg,axis=1)
 if j==10: return np.mean((X-tcmean)/tcsd*sg,axis=1)
 ref=X[hh==0];return np.mean((X-ref.mean(axis=0))/np.maximum(ref.std(axis=0,ddof=1),1e-8)*sg,axis=1)
def stats(hh):
 return np.array([beta_t(score(hh,j),hh,Z)[1] for j,Z in enumerate(Zs)])
obs=stats(h); null=np.array([stats(shuf(h,groups)) for _ in range(5000)])
valid=np.isfinite(null).all(axis=1);null=null[valid]
maxnull=np.max(abs(null),axis=1); mednull=np.median(null,axis=1)
result=[]
for j,f in enumerate(forms):
 yy=score(h,j);b,t=beta_t(yy,h,Zs[j])
 result.append(dict(spec=j+1,covariates=f,score='rank' if j==9 else 'TCGA scale' if j==10 else 'WT scale',n=len(h),beta_per_sd=b/yy.std(ddof=1),t=t,p_maxT=(1+sum(maxnull>=abs(t)))/(1+len(null))))
pd.DataFrame(result).to_csv(out/'specifications.tsv',sep='\t',index=False)
pd.DataFrame(null,columns=[f'spec_{j+1}' for j in range(len(forms))]).to_csv(out/'spec_null.tsv',sep='\t',index=False)
import json
(out/'spec_summary.json').write_text(json.dumps(dict(B=len(null),observed_max_abs=float(max(abs(obs))),maxT_p=(1+sum(maxnull>=max(abs(obs))))/(1+len(null)),observed_median_t=float(np.median(obs)),median_p=(1+sum(mednull>=np.median(obs)))/(1+len(null)),note='New harmonised 11-specification family; not a reconstruction of historical heterogeneous estimands. Labels permuted within HPV by histology, reference scaling recomputed.'),indent=2))
print('spec complete',len(null),flush=True)
