"""Post-review exploratory sensitivity analyses. No patient rows are exported."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,hashlib
out=Path('audit_v48');out.mkdir(exist_ok=True)
src=Path(__file__).read_bytes()
(out/'analysis_sha256.txt').write_text(hashlib.sha256(src).hexdigest(),encoding='utf8')
basecode=Path('analysis_v39.py').read_text(encoding='utf8').split('for name,(d,Y,formula,strata) in cohorts.items():')[0]
exec(basecode.replace('Path("revision_v39")','Path("audit_v48")'))
# Two-sided Spearman permutation on the common 11,710-gene universe.
results=[]
for name in ('CN-CC','Ojesina'):
    d,Y,formula,strata=cohorts[name]
    Z=Zmat(d,formula);R=residual(Y.to_numpy(),Z);ss=(R*R).sum(0)
    h=d.h.to_numpy(float);groups=groups_for(d,strata)
    df=len(h)-np.linalg.matrix_rank(Z)-1
    def tstat(H):
        HR=residual(H.T,Z).T;den=(HR*HR).sum(1)
        cross=HR@R
        return cross/np.sqrt(np.maximum(den[:,None]*(ss[None,:]-cross**2/den[:,None])/df,1e-12))
    # Explicit centring handles ties correctly.
    rr=rankdata(tstat(h[None,:])[0]);rr-=rr.mean()
    obs=float(rr@tc_rank/np.linalg.norm(rr))
    old=pd.read_csv('revision_v39/genome_transfer.tsv',sep='\t')
    oldrho=float(old[(old.analysis==name)&(old.metric=='rho')].observed.iloc[0])
    assert abs(obs-oldrho)<1e-8,(name,obs,oldrho)
    rng2=np.random.default_rng(20261230+(name=='Ojesina'));null=[]
    for start in range(0,5000,32):
        H=np.tile(h,(min(32,5000-start),1))
        for row in H:
            for ix in groups:row[ix]=rng2.permutation(row[ix])
        HR=residual(H.T,Z).T
        ok=(HR*HR).sum(1)>1e-8
        if not ok.any():continue
        ranks=rankdata(tstat(H[ok]),axis=1);ranks-=ranks.mean(axis=1,keepdims=True)
        null.extend(((ranks@tc_rank)/np.linalg.norm(ranks,axis=1)).tolist())
    null=np.asarray(null);ex=int(np.sum(np.abs(null)>=abs(obs)))
    results.append(dict(cohort=name,genes=len(shared),n=len(d),hotspots=int(h.sum()),rho=obs,
      draws=len(null),exceedances=ex,p_two_sided=(1+ex)/(1+len(null)),
      p_one_sided=(1+int(np.sum(null>=obs)))/(1+len(null)),null_mean=float(null.mean()),
      strata='HPV by histology' if name=='CN-CC' else 'histology',
      covariates=formula,seed=20261230+(name=='Ojesina')))
pd.DataFrame(results).to_csv(out/'external_rho.tsv',sep='\t',index=False)

# Case-level 3q arm proxy from GDC masked segments. Exclude the proximal
# pericentromeric band, using GRCh38 q11.2 through qter (94 Mb to 198295559).
manifest=pd.read_csv('analysis/tcga_cesc_cnv_manifest.tsv',sep='\t')
lo,hi=94_000_000,198_295_559
records=[]
for row in manifest.itertuples(index=False):
    path=Path('data/tcga_cesc/gdc_cnv')/(row.file_id+'.seg.tsv')
    if not path.exists():continue
    seg=pd.read_csv(path,sep='\t',dtype={'Chromosome':str})
    seg=seg[seg.Chromosome.isin(['3','chr3'])].copy()
    if seg.empty:continue
    seg=seg.sort_values('Start')
    left=np.maximum(seg.Start.to_numpy(),lo);right=np.minimum(seg.End.to_numpy(),hi)
    length=np.maximum(right-left,0);vals=seg.Segment_Mean.to_numpy(float)
    valid=(length>0)&np.isfinite(vals)
    coverage=float(length[valid].sum()/(hi-lo))
    if coverage<.8 or coverage>1.001:continue
    records.append(dict(case=row.case,score=float(np.average(vals[valid],weights=length[valid]))))
cnv=pd.DataFrame(records).groupby('case').score.median()
td=tm.copy();td['arm3q']=td.index.map(cnv);td=td.dropna(subset=['arm3q'])
score=residual(cnt.loc[weights.index,tm.index].T.to_numpy(),ZT)@weights.to_numpy()
td['score']=pd.Series(score,index=tm.index).reindex(td.index)
arm=[]
for label,formula in [('Clinical',base),('Clinical plus 3q arm proxy',base+' + arm3q')]:
    arm.append(dict(model=label,**hc(td.score.to_numpy(),td,formula)))
pd.DataFrame(arm).to_csv(out/'tcga_3q_arm.tsv',sep='\t',index=False)
print(pd.DataFrame(results).to_string(index=False))
print(pd.DataFrame(arm).to_string(index=False))
print('Segment files retained',len(records),'cases',len(cnv),'analysis cases',len(td))
