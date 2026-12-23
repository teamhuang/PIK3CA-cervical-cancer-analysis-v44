import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
exec(open('crossomic_v37.py',encoding='utf8').read().split("panel=set(genes)")[0])
from pathlib import Path
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests
from lifelines import CoxPHFitter
out=Path('revision_v38')
tcg=pd.read_csv('analysis/a98_pergene_effect.tsv',sep='\t').set_index('gene')
univ=[g for g in tcg.index if g in ri and np.isfinite(tcg.loc[g,'t_tcga'])]
ids=pm.index
X=np.log2(z['rna'][np.ix_([ri[g] for g in univ],[rc.index(s) for s in ids])].astype(float)+1).T
Z=design(pm); M=np.eye(len(pm))-Z@np.linalg.pinv(Z);Y=M@X
h=pm.h.to_numpy();hr=M@h;den=hr@hr;cross=hr@Y
t=cross/np.sqrt(den*np.maximum((Y*Y).sum(0)-cross**2/den,1e-12)/(len(pm)-np.linalg.matrix_rank(Z)-1))
rank=pd.DataFrame(dict(gene=univ,t_tcga=tcg.loc[univ,'t_tcga'].to_numpy(),t_pumc=t))
up=set(rank.nlargest(500,'t_tcga').gene)&set(rank.nlargest(500,'t_pumc').gene)
dn=set(rank.nsmallest(500,'t_tcga').gene)&set(rank.nsmallest(500,'t_pumc').gene)
rank['overlap']=rank.gene.map(lambda g:'up' if g in up else 'down' if g in dn else '')
rank[rank.overlap.ne('')].to_csv(out/'overlap_genes.tsv',sep='\t',index=False)
universe=set(univ); results=[]
for fn in ['go_bp_2023.gmt','CellMarker_2024.gmt','PanglaoDB_Augmented_2021.gmt']:
 rows=[]
 for line in (out/fn).read_text(encoding='utf8').splitlines():
  parts=line.split('\t'); term=parts[0];g=set(x for x in parts[2:] if x)&universe
  if 5<=len(g)<=1500:rows.append((term,g))
 for direction,sel in [('up',up),('down',dn),('combined',up|dn)]:
  tmp=[]
  for term,g in rows:
   overlap=sel&g
   p=hypergeom.sf(len(overlap)-1,len(universe),len(g),len(sel))
   tmp.append(dict(library=fn,group=direction,term=term,universe=len(universe),set_size=len(g),selected=len(sel),overlap=len(overlap),p=p,genes=';'.join(sorted(overlap))))
  adj=multipletests([r['p'] for r in tmp],method='fdr_bh')[1]
  for r,a in zip(tmp,adj):r['q']=a
  results.extend(tmp)
pd.DataFrame(results).sort_values(['library','group','q']).to_csv(out/'functional_enrichment.tsv',sep='\t',index=False)
# Published examples only, not the complete Hossain and Khatun DEG list.
examples=['NAALADL2','SSBP2','PIK3R3','PIK3R1','SFTA1P','MPP3','HSF2BP','FSTL3',
 'CTNNB1','SIRT3','HK2','PFKP','PKM','LDHA','LDHB','SLC2A1','SLC2A4']
rank[rank.gene.isin(examples)].to_csv(out/'literature_gene_checks.tsv',sep='\t',index=False)
# PFS data use source sample-to-patient convention used by a83.
pfs=pd.read_excel('data/pumc_2024_natcomm/MOESM4.xlsx',sheet_name=2)
pfs.columns=pfs.columns.str.strip();pfs=pfs.rename(columns={pfs.columns[0]:'sample',pfs.columns[1]:'time',pfs.columns[2]:'event'})
pfs['time']=pd.to_numeric(pfs.time,errors='coerce');pfs['event']=pd.to_numeric(pfs.event,errors='coerce')
pfs['patient']=pfs['sample'].astype(str).str.replace(r'-\d+$','',regex=True)
full=pd.read_csv('revision_v25/results/patient_level/PUMC_master.tsv',sep='\t')
sv=full[full.complete.astype(str).str.lower().eq('true')].copy()
sv['patient']=sv['sample'].astype(str).str.replace(r'-\d+$','',regex=True)
sv=sv.merge(pfs[['patient','time','event']].drop_duplicates('patient'),on='patient',how='inner')
sv=sv.groupby('patient',as_index=False).agg(score=('score','mean'),age=('age','mean'),group=('group','first'),stage=('stage','first'),time=('time','first'),event=('event','first'),histology=('histology','first'))
sv=sv.dropna(subset=['score','age','time','event']);sv=sv[sv.time>0].copy()
sv['zscore']=(sv.score-sv.score.mean())/sv.score.std()
sv['age_z']=(sv.age-sv.age.mean())/sv.age.std()
sv['scc']=sv.histology.map(hist).eq('SCC').astype(int)
sv['hs']=sv.group.eq('HS').astype(int);sv['advanced']=sv.stage.map(stage).eq('advanced').astype(int)
surv=[]
for label,data,cols in [('age_scc',sv,['zscore','age_z','scc']),('plus_genotype_stage',sv,['zscore','age_z','scc','hs','advanced']),('WT_only',sv[sv.group.eq('WT')],['zscore','age_z','scc','advanced'])]:
 a=data[['time','event']+cols].copy()
 try:
  fit=CoxPHFitter().fit(a,duration_col='time',event_col='event')
  r=fit.summary.loc['zscore']
  surv.append(dict(model=label,n=len(a),events=int(a.event.sum()),HR=r['exp(coef)'],lo=r['exp(coef) lower 95%'],hi=r['exp(coef) upper 95%'],p=r['p'],covariates='+'.join(cols)))
 except Exception as e:surv.append(dict(model=label,error=str(e)))
pd.DataFrame(surv).to_csv(out/'survival_sensitivity.tsv',sep='\t',index=False)
# Specificity: same frozen score, covariates and original patient-level TMB proxy.
import statsmodels.formula.api as smf
d=full[(full.in_maf_ascertained_primary.astype(str).str.lower().eq('true'))|full.group.isin(['OTHER','KD'])].copy(); d['tmb']=d['sample'].map(pd.read_csv('analysis/a119_pumc_tmb.tsv',sep='\t').set_index('Tumor_Sample_Barcode').tmb)
d['hs']=d.group.eq('HS').astype(int);d['other']=d.group.eq('OTHER').astype(int)
d['anymut']=d.group.isin(['HS','OTHER','KD']).astype(int)
wt=d[d.group.eq('WT')].dropna(subset=['tmb']);cut=wt.tmb.median()
d['high_tmb']=(d.tmb>=cut).astype(int)
d['histology']=d.histology.map(hist);d['stage']=d.stage.map(stage);d['hpv']=d.hpv.map(hpv)
spec=[]
for name,sub,formula in [
 ('SCC_HS_WT',d[d.histology.eq('SCC')&d.group.isin(['HS','WT'])],'score ~ hs + age + C(stage) + C(hpv)'),
 ('HS_WT_TMB',d[d.group.isin(['HS','WT'])].dropna(subset=['tmb']),'score ~ hs + age + C(stage) + C(histology) + C(hpv) + tmb'),
 ('OTHER_WT',d[d.group.isin(['OTHER','WT'])],'score ~ other + age + C(stage) + C(histology) + C(hpv)'),
 ('ANY_MUT_WT',d[d.group.isin(['HS','OTHER','KD','WT'])],'score ~ anymut + age + C(stage) + C(histology) + C(hpv)'),
 ('WT_TMB_HIGH_LOW',d[d.group.eq('WT')].dropna(subset=['tmb']),'score ~ high_tmb + age + C(stage) + C(histology) + C(hpv)')]:
 term={'OTHER_WT':'other','ANY_MUT_WT':'anymut','WT_TMB_HIGH_LOW':'high_tmb'}.get(name,'hs')
 try:
  f=smf.ols(formula,sub).fit(cov_type='HC3');sd=sub.score.std();lo,hi=f.conf_int().loc[term]
  spec.append(dict(model=name,n=int(f.nobs),carriers=int(sub[term].sum()),beta_per_sd=f.params[term]/sd,lo=lo/sd,hi=hi/sd,p=f.pvalues[term]))
 except Exception as e:spec.append(dict(model=name,error=str(e)))
pd.DataFrame(spec).to_csv(out/'specificity.tsv',sep='\t',index=False)
print('overlap',len(up),len(dn));print(pd.DataFrame(surv));print(pd.DataFrame(spec))
