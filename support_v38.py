import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.stats import norm,binomtest
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
out=Path('revision_v38')
meta=json.loads(Path('revision_v37/meta.json').read_text())
b=np.array([r['beta_per_sd'] for r in meta['cohorts']]);v=np.array([r['se']**2 for r in meta['cohorts']])
w=1/v;mu=float(w@b/w.sum());se=float(1/np.sqrt(w.sum()))
fixed=dict(beta=mu,se=se,lo=mu-1.96*se,hi=mu+1.96*se,p=float(2*norm.sf(abs(mu/se))),hk=meta['meta'],genes=meta['genes'],mde=[float(2.802*np.sqrt(x)) for x in v])
(out/'meta_fixed.json').write_text(json.dumps(fixed,indent=2))
lf=pd.read_csv(out/'lf_controls.tsv',sep='\t');obs=lf.iloc[0].effect
controls=[]
for name,g in lf.groupby('control'):
 a=g.effect.to_numpy()
 controls.append(dict(control=name,n=len(a),mean=a.mean(),min=a.min(),max=a.max(),exceed=int(sum(a>=obs)) if len(a)>1 else None,p=(1+sum(a>=obs))/(1+len(a)) if len(a)>1 else None))
pd.DataFrame(controls).to_csv(out/'lf_summary.tsv',sep='\t',index=False)
tc=pd.read_csv('analysis/a25_hs14_state_scores.tsv',sep='\t')
d=pd.read_csv('revision_v25/results/patient_level/PUMC_master.tsv',sep='\t')
d=d[d.in_maf_ascertained_primary.astype(str).str.lower().eq('true')]
z=np.load('revision_v35/source/moesm6_cache.npz',allow_pickle=True)
rg=list(map(str,z['rna_genes']));rc=list(map(str,z['rna_cols']));ids=[s for s in d['sample'] if s in rc]
h=d.set_index('sample').loc[ids,'group'].eq('HS').to_numpy()
rows=[]
for g in ['SLC15A2','SLC51A','PIPOX','CXCL17','LNX1','VTCN1','MISP3','SSBP2','RNF183','MAB21L4','C5orf66-AS1','AL512274.1','AL390719.2']:
 td=tc.loc[tc.group.eq('HS'),'g_'+g].mean()-tc.loc[tc.group.eq('WT_strict'),'g_'+g].mean()
 vals=np.log2(z['rna'][rg.index(g),[rc.index(s) for s in ids]].astype(float)+1) if g in rg else np.full(len(ids),np.nan)
 pdiff=np.nanmean(vals[h])-np.nanmean(vals[~h])
 row=dict(gene=g,tcga_delta=td,pumc_rna_delta=pdiff,rna_agree=bool(td*pdiff>0),rna_n=int(np.isfinite(vals).sum()))
 for plat in ['tmt','dia']:
  gg=list(map(str,z[plat+'_genes']));cc=list(map(str,z[plat+'_cols']))
  ix=[i for i,s in enumerate(ids) if s in cc]
  if g in gg:
   vv=z[plat][gg.index(g),[cc.index(ids[i]) for i in ix]].astype(float);hh=h[ix];valid=np.isfinite(vv)
   delta=np.nanmean(vv[hh])-np.nanmean(vv[~hh]) if valid.any() else np.nan
  else:valid=np.array([]);delta=np.nan
  row[plat+'_n']=int(valid.sum());row[plat+'_delta']=delta
 rows.append(row)
pd.DataFrame(rows).to_csv(out/'panel_tumour.tsv',sep='\t',index=False)
# Export every original supplementary table without loss to individually indexed sheets.
old=Document('revision_v37/PIK3CA_HS14_v37_supplementary.docx')
wb=Workbook();index=wb.active;index.title='Index'
index.append(['Sheet','Source or content','New supplementary group'])
groupmap={1:1,2:2,3:3,4:5,5:6,6:8,7:4,8:3,9:8,10:7,11:7,12:6,13:8,14:1,15:3,16:1,17:5,18:4,19:4,20:5,21:6,22:8,23:6,24:3,25:6}
import re
last='Unlabelled';num=0;counter={}
def add_sheet(name,rows,source,group):
 name=re.sub(r'[\\/*?:\[\]]','_',name)[:31]
 if name in wb.sheetnames:name=name[:25]+'_'+str(len(wb.sheetnames))
 ws=wb.create_sheet(name)
 for row in rows:
  ws.append([("'"+str(v)) if isinstance(v,str) and v.startswith(('=','+','@')) else v for v in row])
 ws.freeze_panes='B2'
 if ws.max_row>1:ws.auto_filter.ref=ws.dimensions
 for cell in ws[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='24455C')
 for col in ws.columns:
  letter=col[0].column_letter
  ws.column_dimensions[letter].width=min(55,max(12,max(len(str(c.value or '')) for c in col)+2))
 index.append([name,source,group])
for el in old.element.body:
 if el.tag.endswith('}p'):
  txt=Paragraph(el,old).text.strip()
  if re.match(r'^ST\d+',txt):last=txt
 elif el.tag.endswith('}tbl'):
  num+=1;t=Table(el,old);m=re.match(r'^ST(\d+)',last);n=int(m.group(1)) if m else 0
  counter[n]=counter.get(n,0)+1
  add_sheet(f'oldST{n}_{counter[n]}',[[c.text for c in r.cells] for r in t.rows],last,'S'+str(groupmap.get(n,8)))
for fn,group in [('rank_overlap.tsv',4),('overlap_genes.tsv',4),('functional_enrichment.tsv',4),('lf_controls.tsv',4),('lf_summary.tsv',4),('lf_same_scale.tsv',4),('specifications.tsv',3),('spec_null.tsv',3),('protein_controls.tsv',6),('protein_control_draws.tsv',6),('panel_tumour.tsv',6),('survival_sensitivity.tsv',8),('specificity.tsv',3),('literature_gene_checks.tsv',4),('ojesina_pik3ca_validation.tsv',3),('cgci_gdc_inventory.tsv',1),('cgci_mutation_overlap.tsv',1)]:
 p=out/fn
 if p.exists():
  a=pd.read_csv(p,sep='\t');a=a.astype(object).where(pd.notna(a),None)
  add_sheet(p.stem,[list(a.columns)]+a.values.tolist(),fn,'S'+str(group))
for fn,group in [('ojesina_transfer.json',3),('cgci_feasibility.json',1),('cn_frame_overlap.json',1),('meta_fixed.json',3),('spec_summary.json',3)]:
 p=out/fn
 if p.exists():
  data=json.loads(p.read_text())
  add_sheet(p.stem,[['Field','Value']]+[[k,json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v] for k,v in data.items()],fn,'S'+str(group))
for fn in ['panel_genes.tsv','concordant_molecules.tsv','tcga_selected_heatmap.tsv','crossomic_complete.tsv','crossomic_null.tsv','protein_scores.tsv','external_meta.tsv','cn_protein_inferred_link.tsv','singlecell_patient.tsv','tcga_record_audit.tsv','tcga_record_sensitivity.tsv']:
 p=Path('revision_v37')/fn
 if p.exists():
  a=pd.read_csv(p,sep='\t');a=a.astype(object).where(pd.notna(a),None)
  add_sheet(p.stem,[list(a.columns)]+a.values.tolist(),fn,'S6' if 'protein' in fn or 'omic' in fn else 'S4')
index.freeze_panes='A2';index.column_dimensions['A'].width=30;index.column_dimensions['B'].width=95;index.column_dimensions['C'].width=28
wb.save(out/'Additional_file_2_analysis_tables.xlsx')
print('fixed',fixed,'controls',controls,'sheets',len(wb.sheetnames))
