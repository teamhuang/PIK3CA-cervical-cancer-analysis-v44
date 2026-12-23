from pathlib import Path
import csv,json
from math import isclose
out=Path("revision_v40");out.mkdir(exist_ok=True)
def read(p):
    with open(p,encoding="utf8",newline="") as f:return list(csv.DictReader(f,delimiter="\t"))
spec=read("revision_v38/specifications.tsv")
null=read("revision_v38/spec_null.tsv")
primary=spec[7];t=abs(float(primary["t"]))
single=(1+sum(abs(float(r["spec_8"]))>=t for r in null))/(1+len(null))
adjusted=(1+sum(max(abs(float(r[f"spec_{i}"])) for i in range(1,12))>=t for r in null))/(1+len(null))
assert isclose(float(primary["beta_per_sd"]),0.42305535821116236,rel_tol=1e-10)
assert isclose(single,0.03599280143971206,abs_tol=1e-10)
assert isclose(adjusted,0.07278544291141771,abs_tol=1e-10)
result=dict(beta=float(primary["beta_per_sd"]),single_p=single,max_t_p=adjusted,draws=len(null),
    source="Archived v38 specification and permutation tables; independent arithmetic check, no new model fitting.")
(out/"headline_verification.json").write_text(json.dumps(result,indent=2),encoding="utf8")
print(result)
