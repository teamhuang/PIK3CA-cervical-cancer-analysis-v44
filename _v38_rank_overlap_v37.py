exec(open('analyze_v37.py',encoding='utf8').read().split('results=[]')[0])
tcga=pd.read_csv('analysis/a98_pergene_effect.tsv',sep='\t').set_index('gene')
ids=master.index
univ=[g for g in tcga.index if g in ri and np.isfinite(tcga.loc[g,'t_tcga'])]
X=np.log2(z['rna'][np.ix_([ri[g] for g in univ],[rc.index(s) for s in ids])].astype(float)+1).T
d=master.copy();d['HS']=d.group.eq('HS').astype(int);d['hpv']=d.hpv.map(hpv);d['histology']=d.histology.map(hist);d['stage']=d.stage.map(stage)
Z=np.asarray(patsy.dmatrix('1 + age + C(stage) + C(histology) + C(hpv)',d))
M=np.eye(len(d))-Z@np.linalg.pinv(Z);Y=M@X
ss=(Y*Y).sum(axis=0);h=d.HS.to_numpy(float)
strata=(d.hpv+'|'+d.histology).to_numpy();ix=[np.flatnonzero(strata==s) for s in np.unique(strata)]
tcv=tcga.loc[univ,'t_tcga'].to_numpy();Ns=[50,100,200,500]
sets=[(n,sign,set(np.argsort(sign*tcv)[:n])) for n in Ns for sign in [-1,1]]
def overlap(hh):
 hr=M@hh;den=hr@hr
 if den<1e-8:return None
 cross=hr@Y;rss=np.maximum(ss-cross**2/den,1e-12)
 t=cross/np.sqrt(den*rss/(len(d)-np.linalg.matrix_rank(Z)-1))
 return [len(s.intersection(np.argpartition(sign*t,n-1)[:n])) for n,sign,s in sets]
obs=overlap(h);rng=np.random.default_rng(20261224);null=[]
for _ in range(5000):
 hh=h.copy()
 for ii in ix:hh[ii]=rng.permutation(hh[ii])
 x=overlap(hh)
 if x is not None:null.append(x)
null=np.array(null);out=Path('revision_v38')
from statsmodels.stats.multitest import multipletests
pv=[(1+sum(null[:,j]>=o))/(1+len(null)) for j,o in enumerate(obs)]
adj=multipletests(pv,method='holm')[1]
pd.DataFrame([dict(n=n,direction='up' if sign==-1 else 'down',overlap=o,null_mean=float(null[:,j].mean()),p=pv[j],holm=adj[j],B=len(null),universe=len(univ)) for j,((n,sign,_),o) in enumerate(zip(sets,obs))]).to_csv(out/'rank_overlap.tsv',sep='\t',index=False)
