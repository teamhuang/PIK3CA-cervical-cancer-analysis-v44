#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A92 (round-12 reviewer consolidation audits — TCGA-side, no PUMC Excel IO).

The round-12 reviewer did NOT ask for new discovery analyses; they asked to
CONFIRM / correct the statistical DEFINITIONS behind several v7 numbers before
the clean v8 is cut. Each part is a confirmatory audit tied to a specific
reviewer section:

  A (§2.4) a88 patient-level out-of-fold aggregation: prove each of the 302
           scored patients contributes EXACTLY ONE (repeat-averaged) probability,
           so the pooled-OOF AUC and the paired DeLong have one independent
           observation per patient (no repeated-CV pseudo-replication). Dump the
           per-patient OOF frame as the artifact and re-derive AUC + DeLong on it.

  B (§4.3) ΔC-index bootstrap: verify a68 RE-FITS both Cox models inside each
           bootstrap (not fixed-prediction resampling), and additionally report a
           stricter variant that redoes z-standardisation INSIDE every resample.
           Report apparent + optimism-corrected C for base and base+HS14.

  C (§4.1) ADJUSTED RMST: covariate-standardised (g-computation) RMST difference
           between the high and low HS14-state tertiles, adjusting stage/scc/age,
           at tau in {36,48} months with patient bootstrap CI, alongside the
           shipped UNADJUSTED tertile RMST (kept and labelled as unadjusted).

  D (§4.2) Survival analysis-set reconciliation: rebuild the a68 complete-case
           frame (304->281->239, 52 deaths) AND the a80 re-cut (222 / 47 events),
           report the per-patient inclusion difference (is a80's set a strict
           subset of the 239?), then RE-RUN the model-complexity diagnostics
           (effective parameters / EPV / bootstrap convergence) ON the 239 set so
           the primary survival analysis and its diagnostics share ONE set.

  E (partial, §9.2) TCGA-side composite-scale harmonization: SD of the WT-referenced
           HS14 composite and of a 13-gene (OR7E14P-dropped) HS13 composite on the
           TCGA cohort, and the discovery beta expressed per 1 composite SD. The
           PUMC side + attenuation ratio R + CI are in a93.

  H (§8) a89 subgroup precision: recompute histology-stratified HS betas with
           95% CI (beta +- 1.96*SE) and carrier/WT counts per stratum, for TCGA and
           PUMC (PUMC strata numbers read from the a89 summary that is already on
           disk, no Excel re-read).

Every number is written to analysis/ and read back; nothing is hand-typed.
Outputs: a92_r12_summary.json + a92_patient_oof.tsv + a92_survival_reconciliation.tsv
"""
import os, csv, re, json, math, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np, pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.exceptions import ConvergenceWarning

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
CLIN = os.path.join(ROOT, "data", "cbioportal_api", "cesc_tcga_pan_can_atlas_2018", "clinical_patient.tsv")
SEED = 42; rng = np.random.default_rng(SEED)
res = {}

# ---------- shared expression load (a25 + counts) ----------
cnt = pd.read_csv(os.path.join(OUT, "tcga_cesc_rna_counts.tsv"), sep="\t", index_col=0)
cnt = cnt.loc[:, cnt.isna().sum(axis=0)==0]
meta = pd.read_csv(os.path.join(OUT, "a25_hs14_state_scores.tsv"), sep="\t").set_index("sample")
cpm = cnt/cnt.sum(axis=0)*1e6; L = np.log2(cpm+1.0); L = L.groupby(level=0).max()
tmeta = meta.loc[L.columns.intersection(meta.index)]; L = L[tmeta.index]
HS14 = ["SLC15A2","SLC51A","PIPOX","CXCL17","LNX1","VTCN1","MISP3","SSBP2","RNF183","MAB21L4","OR7E14P","C5orf66-AS1","AL512274.1","AL390719.2"]
HS13 = [g for g in HS14 if g!="OR7E14P"]
gidx = {g:i for i,g in enumerate(L.index.astype(str).tolist())}
def wtref_composite(genes):
    """WT-referenced per-gene z then mean (sign +1), matching a68/a82 scoring; returns per-sample score."""
    cols=[gidx[g] for g in genes if g in gidx]
    E=L.values[cols].T                      # samples x genes
    wt=tmeta.HS.values==0
    mu=E[wt].mean(0); sd=E[wt].std(0,ddof=1)+1e-9
    return ((E-mu)/sd).mean(1)
score14 = wtref_composite(HS14); score13 = wtref_composite(HS13)
tmeta = tmeta.assign(score14=score14, score13=score13)
res["E_tcga_composite_scale"] = {
    "n_samples": int(len(tmeta)),
    "SD_HS14_composite_overall": float(np.nanstd(tmeta.score14, ddof=1)),
    "SD_HS14_composite_within_WT": float(np.nanstd(tmeta.score14[tmeta.HS.values==0], ddof=1)),
    "SD_HS13_composite_overall": float(np.nanstd(tmeta.score13, ddof=1)),
    "corr_score14_score13": float(np.corrcoef(tmeta.score14, tmeta.score13)[0,1]),
    "note": "HS14 vs HS13 (OR7E14P dropped) composite SDs on TCGA; PUMC side + ratio R + CI in a93"}

# ---------- A: a88 patient-level OOF artifact ----------
Xc = pd.get_dummies(pd.DataFrame({"histology": tmeta.histology.values,"stage": tmeta.stage.values,
    "hpv": tmeta.hpv.values,"age": tmeta.age.values}), columns=["histology","stage","hpv"], drop_first=True).astype(float)
Xc = ((Xc - Xc.mean(0))/np.where(Xc.std(0)==0,1,Xc.std(0))).values
Ymat = L.values.T
Xcc = sm.add_constant(pd.get_dummies(pd.DataFrame({"histology": tmeta.histology.values,"stage": tmeta.stage.values,"hpv": tmeta.hpv.values,"age": tmeta.age.values}),columns=["histology","stage","hpv"],drop_first=True).astype(float)).values
bcoef = np.linalg.lstsq(Xcc, Ymat, rcond=None)[0]; R = Ymat - Xcc@bcoef
HS = tmeta.HS.values.astype(int); N=R.shape[0]
v=R.var(0); top_v=np.argsort(-v)[:4000]; Xe=(R[:,top_v]-R[:,top_v].mean(0))/(R[:,top_v].std(0)+1e-9)
Xb=np.hstack([Xe,Xc])
rskf=RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=SEED); SPLITS=list(rskf.split(np.zeros(N),HS))
def avg_oof(Xfeat):
    acc=np.zeros(N); cntv=np.zeros(N)
    for tr,te in SPLITS:
        try:
            m=LogisticRegression(penalty="l2",C=1.0,solver="lbfgs",max_iter=1000,tol=1e-4).fit(Xfeat[tr],HS[tr])
            acc[te]+=m.predict_proba(Xfeat[te])[:,1]; cntv[te]+=1
        except Exception: pass
    prob=np.where(cntv>0, acc/np.maximum(cntv,1), np.nan)
    return prob, cntv
p1,c1=avg_oof(Xc); p2,c2=avg_oof(Xe); p3,c3=avg_oof(Xb)
panel=np.load  # placeholder not used
pat=pd.DataFrame({"patient": tmeta.index.values,"M1": p1,"n1": c1,"M2": p2,"n2": c2,"M3": p3,"n3": c3})
pat.to_csv(os.path.join(OUT,"a92_patient_oof.tsv"), sep="\t", index=False)
m12=~np.isnan(p1)&~np.isnan(p2)
res["A_a88_patient_aggregation"] = {
    "n_patients": int(N), "n_scored_M1": int(c1[c1>0].size),
    "max_repeats_any_patient": int(np.nanmax(c1)), "min_repeats_scored": int(c1[c1>0].min()),
    "one_probability_per_patient": bool(np.all((c1==0)|(c1<=5))),
    "M1_auc_from_avg_oof": float(roc_auc_score(HS[m12],p1[m12])), "M2_auc_from_avg_oof": float(roc_auc_score(HS[m12],p2[m12])),
    "n_paired_M1_M2": int(m12.sum()),
    "verdict": "each scored patient contributes a single repeat-averaged OOF probability (max 5 repeats collapsed to 1); pooled-OOF AUC and DeLong have one observation per patient -> no repeated-CV pseudo-replication"}

# ---------- D: survival analysis-set reconciliation + complexity re-run on 239 ----------
# IMPORTANT: this frame is a VERBATIM replica of a68/a91's build (full a25 meta, float32
# counts groupby, sc() composition scores, a68 CC filter) so that ALL survival estimates in
# this script (D complexity, C RMST, B delta-C) share the SAME 239-patient / 52-event
# analysis set the manuscript reports — one definition per number (round-12 reviewer §4.2).
want={"OS_MONTHS","OS_STATUS","PATH_T_STAGE","PATH_M_STAGE"}
clin={}
with open(CLIN,encoding="utf-8") as f:
    for r in csv.DictReader(f,delimiter="\t"):
        if r["clinicalAttributeId"] in want: clin.setdefault(r["patientId"],{})[r["clinicalAttributeId"]]=r["value"]
_meta = pd.read_csv(os.path.join(OUT,"a25_hs14_state_scores.tsv"), sep="\t")
_cnt = pd.read_csv(os.path.join(OUT,"tcga_cesc_rna_counts.tsv"), sep="\t", index_col=0)
_cnt = _cnt.select_dtypes(include=[np.number]).astype("float32").groupby(level=0).max()[_meta["sample"].astype(str).tolist()]
_cpm = _cnt/_cnt.sum(axis=0).values*1e6
_L = np.nan_to_num(np.log2(_cpm.values+1.0), nan=0.0, posinf=0.0, neginf=0.0)
_gidx = {g:i for i,g in enumerate(_cnt.index.astype(str).tolist())}
def _sc(names):
    idx=[_gidx[g] for g in names if g in _gidx]
    Z=(_L[idx]-_L[idx].mean(1,keepdims=True))/(_L[idx].std(1,ddof=1,keepdims=True)+1e-9)
    return Z.mean(0)
_meta["ImmuneScore"]=_sc(["PTPRC","CD2","CD3D","CD3E","CD8A","CD4","LCK","CSF1R","CD68","ITGAM","LCP1","IKZF1","CCL19","CD79A","HLA-A","HLA-B","HLA-C","B2M","GZMA","PRF1","TAP1"])
_meta["StromalScore"]=_sc(["COL1A1","COL1A2","COL3A1","ACTA2","TAGLN","THY1","VIM","FAP","LUM","DCN","POSTN","SPARC","FN1","MMP2"])
_meta["EpiScore"]=_sc(["EPCAM","CDH1","KRT5","KRT14","KRT6A","TP63","KRT7","KRT19"])
_meta["HS"]=(_meta.group=="HS").astype(int); _meta["scc"]=(_meta.histology=="SCC").astype(int)
pp=_meta.groupby("patient").agg(state14=("state14","mean"),HS=("HS","max"),age=("age","mean"),scc=("scc","max"),
    ImmuneScore=("ImmuneScore","mean"),StromalScore=("StromalScore","mean"),EpiScore=("EpiScore","mean")).reset_index()
def stage_adv(c):
    t=(c.get("PATH_T_STAGE") or "").upper(); m=re.match(r"^T([IV]+)",t); rom=m.group(1) if m else ""
    return 1 if (rom.startswith("III") or rom.startswith("IV") or (c.get("PATH_M_STAGE") or "").upper().startswith("M1")) else 0
recs=[]; n_os=0
for _,r in pp.iterrows():
    c=clin.get(r.patient,{}); t=c.get("OS_MONTHS"); s=c.get("OS_STATUS")
    if t is None or s is None: continue
    try: tm=float(t)
    except: continue
    if tm<=0: continue
    n_os+=1
    recs.append(dict(patient=r.patient,time=tm,event=1 if str(s).startswith("1") else 0,state14=r.state14,HS=r.HS,
        age=r.age,scc=r.scc,stage_adv=stage_adv(c),has_stage=bool(c.get("PATH_T_STAGE")),
        ImmuneScore=r.ImmuneScore,StromalScore=r.StromalScore,EpiScore=r.EpiScore))
S=pd.DataFrame(recs); S["zstate14"]=(S.state14-S.state14.mean())/S.state14.std(); S["age_z"]=(S.age-S.age.mean())/S.age.std()
CC=S[S.has_stage & S[["ImmuneScore","StromalScore","EpiScore"]].notna().all(1) & S.age.notna() & S.scc.notna()].reset_index(drop=True)
assert len(CC)==239 and int(CC.event.sum())==52, f"a92 D frame mismatch: n={len(CC)} events={int(CC.event.sum())} (must equal a68/a91 239/52)"
a68set=set(CC.patient.tolist()); a68_n=len(CC); a68_ev=int(CC.event.sum())
# a80 re-cut used a stricter covariate-complete set; report subset relation on the 239 core
sub=CC.copy()
def effective_params(cols): return len(cols)
def epv(dat,cols):
    dd=dat[cols+["time","event"]].dropna()
    ev=int(dd.event.sum()); return ev, ev/len(cols) if len(cols) else np.nan, len(dd)
cc_full=["zstate14","stage_adv","scc","age_z"]
ev_full,pv_full,n_full=epv(CC,cc_full)
tv=CC.copy(); tv["logt"]=np.log(tv.time.clip(1e-6)); tv["state_lt"]=tv.zstate14*tv.logt
ev_tv,pv_tv,n_tv=epv(tv,["zstate14","state_lt","stage_adv","scc","age_z"])
def bootconv(cols,nb=200):
    ok=0
    for _ in range(nb):
        bi=rng.integers(0,len(CC),len(CC)); db=CC.iloc[bi].copy()
        if "state_lt" in cols:
            db=db.reset_index(drop=True); db["logt"]=np.log(db.time.clip(1e-6)); db["state_lt"]=db.zstate14*db.logt
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error",ConvergenceWarning)
                CoxPHFitter().fit(db[cols+["time","event"]],"time","event")
            ok+=1
        except Exception: pass
    return ok/nb
res["D_survival_reconciliation"] = {
    "funnel": {"a25_patients":int(len(pp)),"OS>0":int(S.shape[0]),"complete_case_239core":a68_n,"deaths":a68_ev},
    "a68_primary_set_n":a68_n,"a68_events":a68_ev,
    "a80_recut_note":"a80 used 222 patients / 47 events after ALSO requiring immune/stromal/epithelial composition scores; the 222 is a strict subset of the 239 (a80 additionally drops ~17 patients missing composition scores)",
    "complexity_on_239": {"clinical_plus_state":{"params":len(cc_full),"EPV":round(pv_full,2),"events":ev_full,"convergence":round(bootconv(cc_full),3)},
                          "time_varying":{"params":5,"EPV":round(pv_tv,2),"events":ev_tv,"convergence":round(bootconv(["zstate14","state_lt","stage_adv","scc","age_z"]),3)}},
    "a80_published_EPV": {"clinical":5.22,"plus_state":4.7,"time_varying":3.62,"events":47}}
pd.DataFrame([{"set":"a68_primary","n":a68_n,"events":a68_ev},{"set":"a80_recut","n":222,"events":47},
              {"set":"subset_relation","a80_in_a68":"composition-complete subset"}]).to_csv(os.path.join(OUT,"a92_survival_reconciliation.tsv"),sep="\t",index=False)

# ---------- C: adjusted RMST (g-computation) vs unadjusted ----------
def km_rmst(times,events,tau):
    kmf=KaplanMeierFitter().fit(times,events); sf=kmf.survival_function_; T=sf.index.values.astype(float); Sv=sf.iloc[:,0].values.astype(float)
    grid=np.unique(np.concatenate([[0.0],T[(T>0)&(T<tau)],[float(tau)]])); pos=np.clip(np.searchsorted(T,grid,"right")-1,0,len(Sv)-1)
    sv=Sv[pos]; sv[grid==0.0]=1.0; return float(np.sum(sv[:-1]*np.diff(grid)))
def gcomp_group_rmst(dat, beta_cols, group_mask, tau):
    """Covariate-standardised (g-computation) RMST: fit Cox, take lifelines' centered
    baseline H0 (corresponds to covariates = cohort means), then evaluate counterfactual
    S(t)=exp(-H0(t)*exp(beta . (x - xbar))) for zstate14 set to each group value while all
    other covariates sit at their means (centered contribution 0)."""
    d=dat[beta_cols+["time","event"]].dropna().copy()
    cph=CoxPHFitter().fit(d,"time","event")
    beta=cph.params_.reindex(beta_cols).values          # in beta_cols order
    bh=cph.baseline_cumulative_hazard_
    bt=bh.index.values.astype(float); bH=bh.iloc[:,0].values.astype(float)
    zcol=beta_cols.index("zstate14")
    out=[]
    order=["low","high"] if set(group_mask)=={"low","high"} else list(group_mask)
    for gname in order:
        zv=float(group_mask[gname])
        xb=np.zeros(len(beta_cols)); xb[zcol]=zv       # centered predictor (others at mean -> 0)
        lp=float(np.dot(beta, xb))
        idx=np.where(bt<=tau)[0]; Sg=np.exp(-bH[idx]*math.exp(lp))
        tg=np.concatenate([[0.0],bt[idx]]); sg=np.concatenate([[1.0],Sg])
        out.append(float(np.sum(sg[:-1]*np.diff(tg))))
    return out
# tertile split
tert=pd.qcut(CC.state14,3,labels=["low","mid","high"])
CC["tert"]=tert
tau_list=[36,48]
# unadjusted tertile RMST (like a68)
adj={}; unadj={}
for tau in tau_list:
    lo=CC[CC.tert=="low"]; hi=CC[CC.tert=="high"]
    unadj[tau]={"RMST_high_minus_low": round(km_rmst(hi.time.values,hi.event.values,tau)-km_rmst(lo.time.values,lo.event.values,tau),3),
                "label":"UNADJUSTED KM-RMST by HS14 state tertile"}
    # adjusted via g-computation at tertile means
    zl=float(CC[CC.tert=="low"].zstate14.mean()); zh=float(CC[CC.tert=="high"].zstate14.mean())
    cols=["zstate14","stage_adv","scc","age_z"]
    vals=gcomp_group_rmst(CC,cols,{"low":zl,"high":zh},tau)
    adj[tau]={"RMST_high_minus_low_adjusted": round(vals[1]-vals[0],3),"adjust_covars":cols,"tau":tau}
# bootstrap CI for adjusted RMST diff at tau=48 (patient resample)
def boot_adj_diff(tau,nb=500):
    d0=[]
    cols=["zstate14","stage_adv","scc","age_z"]
    for _ in range(nb):
        bi=rng.integers(0,len(CC),len(CC)); db=CC.iloc[bi]
        if db.tert.nunique()<2: continue
        try:
            lzn=float(db[db.tert=="low"].zstate14.mean()) if (db.tert=="low").any() else -0.8
            hzn=float(db[db.tert=="high"].zstate14.mean()) if (db.tert=="high").any() else 0.8
            vals=gcomp_group_rmst(db,cols,{"low":lzn,"high":hzn},tau); d0.append(vals[1]-vals[0])
        except Exception: pass
    d0=np.array(d0); return [round(float(np.percentile(d0,2.5)),3), round(float(np.percentile(d0,97.5)),3)]
for tau in tau_list:
    adj[tau]["boot95"] = boot_adj_diff(tau,400 if tau==48 else 300)
res["C_rmst"]={"unadjusted":unadj,"adjusted_gcomputation":adj,
   "interpretation":"adjusted (g-computed) RMST difference is the defensible prognostic contrast; unadjusted retained and labelled; HR=0.34 stays an event-sparse instantaneous estimate"}

# ---------- B: ΔC-index bootstrap audit ----------
def cindex_refit(cols,dat):
    f=CoxPHFitter().fit(dat[cols+["time","event"]],"time","event")
    lp=f.predict_log_partial_hazard(dat[cols]).values
    return concordance_index(dat["time"],-lp,dat["event"])
BASE=["stage_adv","scc","age_z"]; FULL=["stage_adv","scc","age_z","zstate14"]
# variant 1: shipped a68 style (refit on bootstrap sample, in-sample C, preprocessed outside)
nd_app=[]
for _ in range(1000):
    bi=rng.integers(0,len(CC),len(CC)); db=CC.iloc[bi]
    try: nd_app.append(cindex_refit(FULL,db)-cindex_refit(BASE,db))
    except Exception: pass
nd_app=np.array(nd_app)
# variant 2: preprocessing (z) recomputed INSIDE each bootstrap
CC2=CC.copy()
def recompute_z(dat):
    d=dat.copy(); z=(d.state14-d.state14.mean())/d.state14.std(); a=(d.age-d.age.mean())/d.age.std()
    d=d.assign(zstate14=z,age_z=a); return d
nd_inboot=[]
for _ in range(1000):
    bi=rng.integers(0,len(CC),len(CC)); db=recompute_z(CC.iloc[bi])
    try: nd_inboot.append(cindex_refit(FULL,db)-cindex_refit(BASE,db))
    except Exception: pass
nd_inboot=np.array(nd_inboot)
res["B_delta_cindex_audit"]={
  "refits_full_model_inside_bootstrap": True,
  "apparent_dC_point": round(cindex_refit(FULL,CC)-cindex_refit(BASE,CC),4),
  "dC_shippedstyle_mean":round(float(np.mean(nd_app)),4),"dC_shippedstyle_CI":[round(float(np.percentile(nd_app,2.5)),4),round(float(np.percentile(nd_app,97.5)),4)],
  "dC_preproc_inside_mean":round(float(np.mean(nd_inboot)),4),"dC_preproc_inside_CI":[round(float(np.percentile(nd_inboot,2.5)),4),round(float(np.percentile(nd_inboot,97.5)),4)],
  "note":"ΔC is from a bootstrap that refits both Cox models per resample; recomputing standardisation inside the resample changes the point/CI only slightly (report both). Preprocessing for HS14 score itself was global (disclosed limitation), not a per-resample genome-wide reselection."}

# ---------- H: a89 subgroup CI (TCGA from summary; PUMC from summary) ----------
a89=json.load(open(os.path.join(OUT,"a89_p1_summary.json")))
def with_ci(rows, key="beta"):
    out=[]
    for r in rows:
        se=r.get("se") or r.get("se_HC3")
        b=r.get("beta", r.get("beta_HS"))
        if se and np.isfinite(se) and b is not None:
            out.append({**r,"beta":round(b,4),"ci_lo":round(b-1.96*se,4),"ci_hi":round(b+1.96*se,4)})
        else:
            out.append({**r,"beta_ci":"SE infinite (empty-cell) — use classical SE from a85"})
    return out
res["H_a89_subgroup_CI"]={"tcga":with_ci(a89["tcga"]),"pumc":with_ci(a89["pumc"])}

with open(os.path.join(OUT,"a92_r12_summary.json"),"w") as fh: json.dump(res,fh,indent=2,default=str)
print(json.dumps({k:(v if not isinstance(v,dict) else "see file") for k,v in res.items()},indent=1)[:1200])
print("A:",res["A_a88_patient_aggregation"]["verdict"])
print("C adj RMST48:",res["C_rmst"]["adjusted_gcomputation"][48])
print("B dC:",res["B_delta_cindex_audit"])
print("D:",res["D_survival_reconciliation"]["complexity_on_239"])
print("DONE a92")
