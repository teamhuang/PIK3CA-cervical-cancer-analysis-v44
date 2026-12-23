from pathlib import Path
import re,zipfile,io,json
import pandas as pd,fitz,openpyxl
out=Path('revision_v38');p=out/'ojesina'
z=zipfile.ZipFile(next(p.glob('*.zip')))
w=openpyxl.load_workbook(io.BytesIO(z.read(z.namelist()[0])),read_only=True,data_only=True)
sheet=w['Gene Expression and CN values'];header=next(sheet.iter_rows(values_only=True))
rna=set(str(x) for x in header[2:] if str(x).startswith('SGCX-'))
pdf=fitz.open(next(p.glob('*.pdf')))
text='\n'.join(pdf[i].get_text() for i in [66,67])
matches=re.findall(r'(SGCX-(?:NOR|MEX)-\d+)\s+PIK3CA\s+(p\.[^\s]+)',text)
rows=[dict(sample=s,variant=v,in_expression=s in rna,hotspot=v in ['p.E542K','p.E545K']) for s,v in matches]
pd.DataFrame(rows).to_csv(out/'ojesina_pik3ca_validation.tsv',sep='\t',index=False)
result=dict(expression_samples=len(rna),validated_pik3ca_rows=len(rows),hotspot_rows_in_expression=sum(x['in_expression'] and x['hotspot'] for x in rows),note='Supplementary Table 5 is a mutation validation subset. Absence from this table cannot establish wild type. Full sample-level mutation calls and coverage are needed. Sequence data dbGaP phs000600; overlap with other cohorts not fully verified.')
(out/'ojesina_feasibility.json').write_text(json.dumps(result,indent=2))
# Check CN-CC RNA and inferred protein frames without assuming equivalence.
base=Path('external_validation/chinese_cc_mocc')
with (base/'mRNA_FPKM_tumor_pair.txt').open(encoding='utf8') as f: rnah={x for x in next(f).strip().split('\t') if x.startswith('MOCC_')}
link=pd.read_csv(out/'../revision_v37/cn_protein_inferred_link.tsv',sep='\t')
mut=pd.read_csv(base/'mutation.sta.final_98_hgvs.txt',sep='\t',low_memory=False)
wes=set(mut.Tumor_Sample_Barcode)
res=dict(rna_columns=len(rnah),inferred_protein_columns=len(link),shared_rna_inferred_ids=len(rnah&set(link['sample'])),rna_with_mutation_record=len(rnah&wes),inferred_protein_with_mutation_record=len(set(link['sample'])&wes),note='An any-mutation record is not site coverage. Protein IDs remain inferred.')
(out/'cn_frame_overlap.json').write_text(json.dumps(res,indent=2))
print(result,res)
