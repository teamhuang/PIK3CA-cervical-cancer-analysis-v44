import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import csv,json,glob
import numpy as np,pandas as pd
import statsmodels.formula.api as smf
import patsy
from scipy import stats,optimize
out=Path('revision_v37');out.mkdir(exist_ok=True)
tc=pd.read_csv('analysis/a25_hs14_state_scores.tsv',sep='\t')
genes=['SLC15A2','SLC51A','PIPOX','CXCL17','LNX1','VTCN1','MISP3','SSBP2','RNF183','MAB21L4','C5orf66-AS1','AL512274.1','AL390719.2']
dirs={g:1 if tc.loc[tc.group.eq('HS'),'g_'+g].mean()>=tc.loc[tc.group.eq('WT_strict'),'g_'+g].mean() else -1 for g in genes}
master=pd.read_csv('revision_v25/results/patient_level/PUMC_master.tsv',sep='\t')
master=master[master.in_maf_ascertained_primary.astype(str).str.lower().eq('true')].copy().set_index('sample')
z=np.load('revision_v35/source/moesm6_cache.npz',allow_pickle=True)
rg=list(map(str,z['rna_genes'])); rc=list(map(str,z['rna_cols'])); ri={g:i for i,g in enumerate(rg)}
ccdir=Path('external_validation/chinese_cc_mocc')
if not (ccdir/'mRNA_FPKM_tumor_pair.txt').exists(): ccdir=Path('data/cn_cc/Chinese-CC-MOCC-v1.0.0-main/data')
with (ccdir/'mRNA_FPKM_tumor_pair.txt').open(encoding='utf8') as f:
 hdr=next(f).rstrip('\n').split('\t'); rows={}
 for l in f:
  parts=l.rstrip('\n').split('\t')
  if parts[0] in genes: rows[parts[0]]=list(map(float,parts[1:]))
common=[g for g in genes if g in rows and g in ri]
P=np.log2(z['rna'][np.ix_([ri[g] for g in common],[rc.index(s) for s in master.index])].astype(float)+1).T
ccmat=np.log2(np.array([rows[g] for g in common]).T+1); cm=pd.DataFrame(ccmat,index=hdr if len(hdr)==len(ccmat) else hdr[1:],columns=common)
clinpath=Path('external_validation/chinese_cc_mocc/supp/pbio.3004029.s008.xlsx')
cl=pd.read_excel(clinpath,sheet_name='S1 Table',header=1).set_index('Sample_id')
mut=pd.read_csv(ccdir/'mutation.sta.final_98_hgvs.txt',sep='\t',low_memory=False)
pi=mut[mut.Hugo_Symbol.eq('PIK3CA')]; groups={}
for sample,df in pi.groupby('Tumor_Sample_Barcode'):
 pc=' '.join(df.Protein_Change.astype(str));groups[sample]='HS' if any(x in pc for x in ['E542K','E545K']) else 'OTHER'
cg=pd.DataFrame(index=cm.index);cg['group']=[groups.get(s,'WT') for s in cg.index];cg=cg[cg.group.isin(['HS','WT'])].copy()
cg['HS']=cg.group.eq('HS').astype(int);cg['age']=pd.to_numeric(cl.reindex(cg.index)['Age'],errors='coerce')
cg['stage']=cl.reindex(cg.index)['Stage_FIGO'].astype(str);cg['histology']=cl.reindex(cg.index)['Tumor_type'].astype(str);cg['hpv']=cl.reindex(cg.index)['Final HPV type'].astype(str)
def hpv(s):
 s=str(s).upper()
 if 'NEGATIVE' in s:return 'negative'
 if ';' in s or '/' in s:return 'coinfection'
 if 'HPV16' in s:return '16'
 if 'HPV18' in s:return '18'
 return 'other'
def stage(s):
 import re
 if str(s).lower() in ['early','advanced','unknown']: return str(s).lower()
 m=re.search(r'(IV|III|II|I)',str(s).upper());return 'advanced' if m and m.group(1) in ['III','IV'] else 'early' if m else 'unknown'
def hist(s):
 s=str(s).upper();return 'SCC' if 'SQUAM' in s and 'ADENO' not in s or s=='SCC' else 'ADC' if 'ADENO' in s or s=='ADC' else 'other'
def prepare(df,X):
 d=df.copy();d['stage']=d.stage.map(stage);d['histology']=d.histology.map(hist);d['hpv']=d.hpv.map(hpv)
 d['age']=pd.to_numeric(d.age,errors='coerce');h=d.HS.to_numpy(int).astype(bool)
 mu=np.nanmean(X[~h],axis=0);sd=np.nanstd(X[~h],axis=0,ddof=1);sd[sd==0]=1
 d['score']=np.mean((X-mu)/sd*np.array([dirs[g] for g in common]),axis=1)
 return d.dropna(subset=['score','age'])
pm=master.rename(columns={'HS':'HS'});pm['HS']=pm.group.eq('HS').astype(int)
pm=prepare(pm,P);cn=prepare(cg,cm.loc[cg.index,common].to_numpy())
results=[]
for name,d in [('PUMC',pm),('CN-CC',cn)]:
 fit=smf.ols('score ~ HS + age + C(stage) + C(histology) + C(hpv)',data=d).fit(cov_type='HC3')
 sd=d.score.std(ddof=1); b=float(fit.params.HS/sd);se=float(fit.bse.HS/sd)
 if not np.isfinite(se) or se<=0: raise ValueError('Nonestimable HC3')
 results.append(dict(cohort=name,n=len(d),n_hs=int(d.HS.sum()),beta_per_sd=b,se=se,ci_lo=b-1.96*se,ci_hi=b+1.96*se,p=float(2*stats.norm.sf(abs(b/se))),n_genes=len(common)))
# Paule–Mandel random effects and Hartung–Knapp interval, two external cohorts only.
y=np.array([r['beta_per_sd'] for r in results]);v=np.array([r['se']**2 for r in results]);k=len(y)
def q(t):
 w=1/(v+t);return float(np.sum(w*(y-np.sum(w*y)/sum(w))**2))
tau=0 if q(0)<=k-1 else optimize.brentq(lambda t:q(t)-(k-1),0,10000)
w=1/(v+tau);mean=float(sum(w*y)/sum(w));hk=float(np.sqrt(np.sum(w*(y-mean)**2)/(k-1)/sum(w)));margin=stats.t.ppf(.975,k-1)*hk
meta=dict(k=k,method='Paule–Mandel, Hartung–Knapp t interval',beta=mean,ci_lo=float(mean-margin),ci_hi=float(mean+margin),tau2=float(tau),I2=float(max(0,(q(0)-(k-1))/q(0))) if q(0)>0 else 0,note='Exploratory after prior inspection. Common available genes; within-cohort WT scaling and total-score SD. No TCGA or CGCI pooled. Two studies only.')
pd.DataFrame(results).to_csv(out/'external_meta.tsv',sep='\t',index=False)
(out/'meta.json').write_text(json.dumps(dict(genes=common,cohorts=results,meta=meta),indent=2),encoding='utf8')
# Conditional patient-label permutation within HPV x histology strata on fixed observed score.
d=pm.copy();d['stratum']=d.hpv.astype(str)+'|'+d.histology.astype(str)
Z=patsy.dmatrix('1 + age + C(stage) + C(histology) + C(hpv)',d,return_type='dataframe').to_numpy();M=np.eye(len(d))-Z@np.linalg.pinv(Z);h=d.HS.to_numpy(float);y=d.score.to_numpy();rng=np.random.default_rng(20261222)
def tstat(h):
 hr=M@h;yr=M@y;b=hr@yr/(hr@hr);res=yr-b*hr;df=len(y)-np.linalg.matrix_rank(Z)-1
 return float(b/np.sqrt((res@res/df)/(hr@hr)))
obs=tstat(h);null=[]
strata=[np.flatnonzero(d.stratum.to_numpy()==s) for s in d.stratum.unique()]
for _ in range(5000):
 hp=h.copy()
 for ix in strata: hp[ix]=rng.permutation(hp[ix])
 if np.linalg.norm(M@hp)>1e-8: null.append(tstat(hp))
p=(1+sum(abs(t)>=abs(obs) for t in null))/(1+len(null))
perm=dict(n=len(d),genes=common,observed_t=obs,p_two_sided=p,B_valid=len(null),strata=len(strata),mixed_strata=sum(len(set(h[ix]))>1 for ix in strata),note='Exploratory common-gene score held fixed; labels permuted within HPV/histology strata, adjusted for age/stage/histology/HPV. Assumes exchangeability within strata; score reference estimated in observed WT. Not the original 13-gene primary test.')
(out/'permutation.json').write_text(json.dumps(perm,indent=2),encoding='utf8')
f2=json.loads(Path('data/cgci_htmcp_cc/file2case_rna.json').read_text());m2=json.loads(Path('data/cgci_htmcp_cc/mafuuid2case.json').read_text());
print('CGCI overlap',len(set(f2.values())&set(m2.values())),'common genes',common);print(results,meta,perm)
