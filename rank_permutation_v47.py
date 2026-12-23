"""Exploratory conditional label permutation for harmonised Spearman rho."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import json
from scipy.stats import rankdata, spearmanr
exec(Path('_v38_rank_overlap_v37.py').read_text(encoding='utf8').split('sets=')[0])
from scipy.stats import rankdata, spearmanr
observed=float(spearmanr(tcv, (M@h)@Y / np.sqrt(
    (M@h)@(M@h)*np.maximum(ss-((M@h)@Y)**2/((M@h)@(M@h)),1e-12)/
    (len(d)-np.linalg.matrix_rank(Z)-1))).statistic)
assert len(tcv)==16025 and round(observed,3)==0.363,(len(tcv),observed)
tr=rankdata(tcv);tr-=tr.mean();tr/=np.linalg.norm(tr)
rng=np.random.default_rng(20261224); values=[]
df=len(d)-np.linalg.matrix_rank(Z)-1
for start in range(0,5000,64):
    H=np.tile(h,(min(64,5000-start),1))
    for row in H:
        for ii in ix: row[ii]=rng.permutation(row[ii])
    HR=H@M.T
    den=(HR*HR).sum(axis=1)
    cross=HR@Y
    valid=den>1e-8
    cross=cross[valid];den=den[valid,None]
    t=cross/np.sqrt(den*np.maximum(ss[None,:]-cross**2/den,1e-12)/df)
    ranks=rankdata(t,axis=1);ranks-=ranks.mean(axis=1,keepdims=True)
    values.extend((ranks@tr/np.linalg.norm(ranks,axis=1)).tolist())
v=np.array(values);n=int(np.sum(np.abs(v)>=abs(observed)))
result=dict(observed=observed,draws=len(v),exceedances=n,
    p_two_sided=(n+1)/(len(v)+1),null_mean=float(v.mean()),
    null_sd=float(v.std(ddof=1)),seed=20261224,
    method='Fixed TCGA t statistics; PUMC labels permuted within HPV-by-histology strata; clinical covariates age, stage, histology, HPV; two-sided absolute Spearman rho; add-one.')
Path('audit_v47/rank_permutation.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(result)
