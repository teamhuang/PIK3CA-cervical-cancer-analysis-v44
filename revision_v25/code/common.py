from pathlib import Path
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

REV=Path(__file__).resolve().parents[1]
ROOT=Path(os.getenv("GM_PROJECT_ROOT",str(REV.parent)))
OUT=Path(os.getenv("GM_OUTPUT_DIR",str(REV/"results")))
LOCAL=OUT/"patient_level"
LOCAL.mkdir(parents=True,exist_ok=True)
GENES=pd.read_csv(ROOT/"analysis/TCGA-HS-state_v1.1_HS14.tsv",sep="\t").gene.tolist()
HS13=[x for x in GENES if x!="OR7E14P"]
SHARED8=["SLC15A2","SLC51A","PIPOX","CXCL17","LNX1","MISP3","SSBP2","MAB21L4"]
CORE={"E542K","E545K"}
KINASE={"H1047R","H1047L","H1047Q","H1047Y","G1049R","G1049S","M1043V","G1064V","T1025S","T1025A"}
BASE="HS + age + C(stage) + C(histology) + C(hpv)"

def local_table(frame,name):
    frame.to_csv(LOCAL/(name+".tsv"),sep="\t",index=False)

def wt_score(matrix,groups,genes):
    sub=matrix.loc[:,genes].astype(float)
    wt=sub.loc[groups.reindex(sub.index).eq("WT")]
    sd=wt.std(ddof=1)
    if (sd<=0).any() or sd.isna().any() or sub.isna().any().any():
        raise ValueError("Missing or invariant signature member")
    return ((sub-wt.mean())/sd).mean(axis=1)

def fit(frame,cohort,label,genes,model=BASE,term="HS",cov="nonrobust",outcome="score"):
    fit=smf.ols(outcome+" ~ "+model,data=frame,missing="raise").fit(cov_type=cov)
    b=float(fit.params[term]);lo,hi=fit.conf_int().loc[term]
    scale=float(frame[outcome].std(ddof=1))
    return dict(cohort=cohort,analysis=label,genes=genes,n=int(fit.nobs),HS=int(frame.HS.sum()),WT=int(frame.group.eq("WT").sum()),beta=b,lo=float(lo),hi=float(hi),p=float(fit.pvalues[term]),score_sd=scale,beta_sd=b/scale,lo_sd=lo/scale,hi_sd=hi/scale,formula=model,covariance=cov)
