import requests,json
from pathlib import Path
from collections import defaultdict
out=Path('revision_v38');s=requests.Session()
flt={'op':'in','content':{'field':'cases.project.project_id','value':['CGCI-HTMCP-CC']}}
params={'filters':json.dumps(flt),'facets':'data_type,experimental_strategy,access','size':'0'}
r=s.get('https://api.gdc.cancer.gov/files',params=params,timeout=45);r.raise_for_status()
facets=r.json()['data']['aggregations']
print('facets',json.dumps(facets)[:2200],flush=True)
params={'filters':json.dumps(flt),'fields':'file_id,file_name,data_type,experimental_strategy,access,cases.submitter_id,cases.samples.submitter_id','size':'10000'}
r=s.get('https://api.gdc.cancer.gov/files',params=params,timeout=60);r.raise_for_status()
hits=r.json()['data']['hits'];types=defaultdict(set);files=defaultdict(int)
for f in hits:
 key=(f.get('data_type'),f.get('experimental_strategy'),f.get('access'));files[key]+=1
 for case in f.get('cases',[]):
  if case.get('submitter_id'):types[key].add(case['submitter_id'])
rows=[dict(data_type=k[0],strategy=k[1],access=k[2],files=v,cases=len(types[k])) for k,v in files.items()]
import pandas as pd
pd.DataFrame(rows).to_csv(out/'cgci_gdc_inventory.tsv',sep='\t',index=False)
rna=set().union(*(v for k,v in types.items() if k[0]=='Gene Expression Quantification'))
pd.DataFrame([dict(data_type=k[0],strategy=k[1],access=k[2],cases=len(v),rna_overlap=len(v&rna)) for k,v in types.items() if 'Mutation' in str(k[0]) or 'Variation' in str(k[0])]).to_csv(out/'cgci_mutation_overlap.tsv',sep='\t',index=False)
mut=set().union(*(v for k,v in types.items() if 'Mutation' in str(k[0]) or 'Variation' in str(k[0])))
local=Path('data/cgci_htmcp_cc')
a=set(json.loads((local/'file2case_rna.json').read_text()).values());b=set(json.loads((local/'mafuuid2case.json').read_text()).values())
result=dict(gdc_files=len(hits),rna_cases=len(rna),mutation_cases=len(mut),matched_cases=len(rna&mut),local_rna_cases=len(a),local_maf_cases=len(b),local_overlap=len(a&b),note='Public GDC metadata inventory only. Assay labels and access differ. Patient-level variant coverage and hotspot count require matched accessible calls. No independent transfer was run.')
(out/'cgci_feasibility.json').write_text(json.dumps(result,indent=2))
print(result)
