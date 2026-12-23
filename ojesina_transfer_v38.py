"""Exploratory transfer. Freeze this file before reading expression contrasts."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import io,zipfile,json,hashlib,datetime
import openpyxl,pandas as pd,numpy as np,statsmodels.formula.api as smf
out=Path('revision_v38');p=out/'ojesina'
src=next(p.glob('*MOESM28*'));w=openpyxl.load_workbook(src,read_only=True,data_only=True)
rr=list(w.active.values);meta=pd.DataFrame(rr[1:],columns=rr[0]).dropna(subset=['Individual_id']).set_index('Individual_id')
meta=meta[meta['RNASeq done'].astype(str).str.lower().eq('yes')].copy()
def group(v):
 if v is None or str(v).strip() in ['','None','NA']:return 'WT_record'
 if any(s in str(v) for s in ['E542K','E545K']):return 'HS'
 return 'OTHER'
meta['group']=meta.PIK3CA.map(group)
z=zipfile.ZipFile(next(p.glob('*.zip')));w=openpyxl.load_workbook(io.BytesIO(z.read(z.namelist()[0])),read_only=True,data_only=True)
it=w['Gene Expression and CN values'].iter_rows(values_only=True);header=next(it);ids=list(header[2:])
panel=['SLC15A2','SLC51A','PIPOX','CXCL17','LNX1','VTCN1','MISP3','SSBP2','RNF183','MAB21L4','C5orf66-AS1','AL512274.1','AL390719.2']
vals={}
for r in it:
 if r[0] in panel and r[1]=='Exp':vals[r[0]]=pd.Series(r[2:],index=ids,dtype=float)
g=[x for x in panel if x in vals]
if len(g)<3:raise RuntimeError('Insufficient available panel genes')
d=meta.loc[meta.index.intersection(ids)].copy()
d=d[d.group.isin(['HS','WT_record'])].copy()
X=pd.DataFrame(vals).loc[d.index,g].astype(float)
keep=X.notna().all(axis=1)&pd.to_numeric(d.Age,errors='coerce').notna()
d=d.loc[keep].copy();X=X.loc[keep]
wt=d.group.eq('WT_record');d['score']=((X-X.loc[wt].mean())/X.loc[wt].std(ddof=1)).mean(axis=1)
d['hs']=d.group.eq('HS').astype(int);d['age']=pd.to_numeric(d.Age);d['scc']=d.Histology.astype(str).str.contains('Squamous',case=False).astype(int)
fit=smf.ols('score ~ hs + age + scc',d).fit(cov_type='HC3')
sd=d.score.std(ddof=1);b=fit.params.hs/sd;se=fit.bse.hs/sd
from scipy.stats import norm
result=dict(n=len(d),hotspots=int(d.hs.sum()),reference=int(wt.sum()),genes=g,beta_per_sd=float(b),ci_lo=float(b-1.96*se),ci_hi=float(b+1.96*se),p=float(2*norm.sf(abs(b/se))),mde_80=float(2.802*se),note='Exploratory, available panel genes only; age and SCC adjusted. Reference is no recorded PIK3CA variant in published source table, with uncertain site coverage. No HPV/stage adjustment. Patient overlap with other cohorts unverified.')
(out/'ojesina_transfer.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(result)
