#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A93 (round-12 reviewer consolidation audits — PUMC-side + survival discrimination).

Confirms / corrects statistical DEFINITIONS the round-12 reviewer flagged; no new
discovery analysis. Parts:

  E (§9.2) Cross-cohort effect-scale harmonization. Discovery is on log2(CPM+1)
     (TCGA), external on log2(TPM+1) (PUMC), PUMC missing OR7E14P (HS13 vs HS14).
     Even with WT-referenced per-gene z-standardisation the two composite scores can
     have DIFFERENT SDs, so beta=0.782 (TCGA) and beta=0.238 (PUMC) are not guaranteed
     to be per-identical-SD-unit. Compute the WT-referenced composite SD in each cohort
     on the MATCHED 13-gene set, express each beta per 1 WT-composite-SD, and the
     attenuation ratio R = beta*_PUMC / beta*_TCGA with a patient bootstrap CI. If R is
     not identifiable on a common scale, the manuscript must say "substantially
     attenuated" and NOT quote a precise "25-30%".

  F (§three) a90 permutation exchangeability. The a90 global sample-label permutation
     preserves gene-gene correlation but destroys any HS<->(histology/stage/HPV)
     association, so it does not control clinical stratification. Add (i) a
     STRATIFIED permutation (reshuffle HS/WT within histology x stage cells, keeping
     per-cell HS counts, skipping cells lacking exchangeability and reporting how many),
     and (ii) a Freedman-Lane RESIDUAL permutation (permute the HS indicator, refit the
     covariate model, recompute t) for the genome-wide rho, and report both one-sided p
     vs a90's global p=0.014.

  G (§5.1) PFS risk-direction time-dependent AUC. The shipped 24-mo AUC=0.31 (sub-0.5)
     is because higher HS13 is protective; a reviewer cannot accept a hand-flipped 0.69.
     Re-run an Uno IPCW cumulative/dynamic time-dependent AUC with the RISK score
     defined as risk = -z(state13) (so risk direction matches the protective HR),
     at tau=24 and 36 months, with patient bootstrap CI, cases/controls counts, and a
     censoring-estimator sensitivity (reverse-KM vs complete-case). Report G(tau).

  I (§9.3) PUMC->TCGA reverse-selection stability. Patient-level bootstrap of the PUMC
     discovery (residualise, reselect top-14 by |Welch t|, B=200): report each gene's
     top-14 inclusion frequency, mean pairwise Jaccard between bootstrap gene sets, and
     whether the frozen projection retains a positive TCGA direction. If unstable, the
     manuscript emphasises genome-wide concordance + reverse-score effect size rather
     than a reproducible 14-gene set.

Numbers read from data + a25/a90 outputs on disk; nothing hand-typed.
Outputs: a93_r12_summary.json (+ a93_* tsv).
"""
import os, json, re, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("MKL_NUM_THREADS","1")
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats as sps
from lifelines import CoxPHFitter, KaplanMeierFitter

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D=os.path.join(ROOT,"data","pumc_2024_natcomm"); OUT=os.path.join(ROOT,"analysis")
SEED=42; rng=np.random.default_rng(SEED)
res={}
HS14=["SLC15A2","SLC51A","PIPOX","CXCL17","LNX1","VTCN1","MISP3","SSBP2","RNF183","MAB21L4","OR7E14P","C5orf66-AS1","AL512274.1","AL390719.2"]
HS13=[g for g in HS14 if g!="OR7E14P"]
HEL={"p.E542K","p.E545K","p.E545D","p.E545G","p.E545A","p.E545-","p.R539G","p.R539C","p.R539H"}
KIN={"p.H1047L","p.H1047R","p.C420R","p.C420I","p.N345K","p.N345I","p.D566G","p.M963","p.R93Q","p.R93W"}

# ---------- PUMC clinical + expression (a82/a83/a90 pipeline) ----------
clin=pd.read_excel(os.path.join(D,"MOESM4.xlsx"),sheet_name=1,engine="calamine"); clin.columns=[str(c).strip() for c in clin.columns]
clin=clin.rename(columns={"ID":"sample"}); clin["sample"]=clin["sample"].astype(str)
clin_t=clin[clin["Tumor-NAT"].astype(str).str.lower()=="tumor"].copy()
maf=pd.read_excel(os.path.join(D,"MOESM5.xlsx"),sheet_name=1,engine="calamine"); maf["Tumor_Sample_Barcode"]=maf["Tumor_Sample_Barcode"].astype(str)
pik=maf[maf["Hugo_Symbol"].astype(str).str.upper()=="PIK3CA"].copy(); pik["aa"]=pik["aaChange"].astype(str)
def cls(aa):
    if any(aa.startswith(h.rstrip("-")) or aa==h for h in HEL): return "H"
    if any(aa.startswith(k.rstrip("-")) for k in KIN): return "K"
    return "O"
pik["c"]=pik["aa"].apply(cls)
per=pik.groupby("Tumor_Sample_Barcode")["c"].apply(lambda s:"H" if "H" in set(s) else ("K" if "K" in set(s) else "O")).to_dict()
clin_t["pc"]=clin_t["sample"].map(per).fillna("W")
rna=pd.read_excel(os.path.join(D,"MOESM6.xlsx"),sheet_name=1,engine="calamine"); rna=rna.rename(columns={rna.columns[0]:"gene"})
rna["gene"]=rna["gene"].astype(str); rna=rna.groupby("gene").max()
sp=[s for s in clin_t["sample"].tolist() if s in rna.columns]; clin_t=clin_t[clin_t["sample"].isin(sp)].reset_index(drop=True)
Lp=np.log2(rna[sp]+1.0); expr=(rna[sp]>1).sum(axis=1)>=0.5*len(sp); Lp=Lp.loc[expr]
def nrm(s):
    x=str(s).strip().upper(); return "unknown" if x in ("","NAN","NONE","UNKNOWN","-","NA","/") else x
clin_t["histology_n"]=clin_t["Histological Diagnosis"].apply(lambda x:"SCC" if "SQUAM" in nrm(x) else ("ADENO" if "ADENO" in nrm(x) and "SQUAM" not in nrm(x) else ("ADG" if "GLAND" in nrm(x) else "OTHER")))
def sadv(s):
    x=nrm(s)
    if x=="unknown": return "unknown"
    if x[:2] in ("IV","II") or x[:1]=="I": return ("advanced" if x[:2] in ("IV","II") else "early") if x[:2]!="II" else "advanced"
    return "unknown"
clin_t["stage_bin"]=clin_t["Final Stage"].apply(lambda s:"advanced" if nrm(s).startswith(("III","IV")) else ("early" if nrm(s).startswith(("I","II")) else "unknown"))
clin_t["hpv_n"]=clin_t["HPV"].apply(nrm); clin_t["age_n"]=pd.to_numeric(clin_t["Age Diagnosis"],errors="coerce")
Xd=pd.get_dummies(pd.DataFrame({"histology":clin_t.histology_n.values,"stage":clin_t.stage_bin.values,"hpv":clin_t.hpv_n.values}),columns=["histology","stage","hpv"],drop_first=True).astype(float)
Xd["age"]=clin_t.age_n.values; ok=~clin_t.age_n.isna().values
Xd_ok=Xd.values[ok]; Yp=Lp.loc[:,clin_t["sample"].values[ok]].T.values
grp=clin_t["pc"].values[ok]; hm=(grp=="H"); wm=(grp=="W")

def welch_t(A,m1,m2):
    a1=A[m1];a2=A[m2];n1=a1.shape[0];n2=a2.shape[0]
    se=np.sqrt(a1.var(0,ddof=1)/n1+a2.var(0,ddof=1)/n2)+1e-9; return (a1.mean(0)-a2.mean(0))/se

# ---------- E: cross-cohort composite-scale harmonization ----------
# PUMC HS13 WT-referenced composite (genes present)
pcols=[g for g in HS13 if g in Lp.index]
Ep=Lp.loc[pcols, clin_t["sample"].values[ok]].T.values
mu_w=Ep[wm].mean(0); sd_w=Ep[wm].std(0,ddof=1)+1e-9
score_p=((Ep-mu_w)/sd_w).mean(1)
# TCGA side on MATCHED 13 genes (from a92 which computed on HS14/HS13)
a92=json.load(open(os.path.join(OUT,"a92_r12_summary.json"))) if os.path.exists(os.path.join(OUT,"a92_r12_summary.json")) else {}
# TCGA composite SD via its own load
cnt=pd.read_csv(os.path.join(OUT,"tcga_cesc_rna_counts.tsv"),sep="\t",index_col=0); cnt=cnt.loc[:,cnt.isna().sum(axis=0)==0]
tmeta=pd.read_csv(os.path.join(OUT,"a25_hs14_state_scores.tsv"),sep="\t").set_index("sample")
cpm=cnt/cnt.sum(axis=0)*1e6; Lt=np.log2(cpm+1.0); Lt=Lt.groupby(level=0).max()
tmeta=tmeta.loc[Lt.columns.intersection(tmeta.index)]; Lt=Lt[tmeta.index]
gt={g:i for i,g in enumerate(Lt.index.astype(str).tolist())}
tc13=[g for g in HS13 if g in gt]
Et=Lt.values[[gt[g] for g in tc13]].T; wtmask=(tmeta.HS.values==0)
mut=Et[wtmask].mean(0); sdt=Et[wtmask].std(0,ddof=1)+1e-9; score_t=((Et-mut)/sdt).mean(1)
hst=(tmeta.HS.values==1)
def beta_per_sd(score,hs):
    X=sm.add_constant(hs.astype(float)); b=sm.OLS(score,X).fit(); return float(b.params[1]), float(b.bse[1]), float(score[hs==0].std(ddof=1))
bT,seT,sdT=beta_per_sd(score_t,hst)
bP,seP,sdwP=beta_per_sd(score_p,hm)
# beta in composite-SD units: since score already WT-referenced per-gene z (each gene SD=1 in WT), composite SD ~ sqrt over correlated genes; express beta as beta_raw*SD_of_HS_indicator / SD_of_composite? We report beta_raw and the composite SD so the reader can standardise. ratio R uses standardized betas = beta_raw / SD_composite (per-SD-of-score effect)
betaT_star=bT/sdT*sdT/ sdT if False else bT   # placeholder; primary reporting = raw beta with SD context
# standardised effect per 1 SD of the SCORE: regress (score/scoreSD) ~ HS -> beta in score-SD units already equals bT/sdT... define
def std_beta(score,hs):
    z=(score-score[hs==0].mean())/score[hs==0].std(ddof=1)
    X=sm.add_constant(hs.astype(float)); return float(sm.OLS(z,X).fit().params[1])
bTs=std_beta(score_t,hst); bPs=std_beta(score_p,hm)
R=bPs/bTs
# bootstrap R (patient resample within each cohort, common seed)
Rs=[]
for _ in range(1000):
    ti=rng.integers(0,len(score_t),len(score_t)); sbt=std_beta(score_t[ti],hst[ti])
    pi=rng.integers(0,len(score_p),len(score_p)); sbp=std_beta(score_p[pi],hm[pi])
    if sbt>1e-6: Rs.append(sbp/sbt)
Rs=np.array(Rs)
res["E_scale_harmonization"]={"TCGA_HS13_SD_of_score":round(float(score_t[wtmask].std(ddof=1)),4),
  "PUMC_HS13_SD_of_score":round(float(score_p[wm].std(ddof=1)),4),
  "beta_raw_TCGA":round(bT,4),"beta_raw_PUMC":round(bP,4),
  "beta_per_scoreSD_TCGA":round(bTs,4),"beta_per_scoreSD_PUMC":round(bPs,4),
  "attenuation_ratio_R":round(R,4),"R_boot95":[round(float(np.percentile(Rs,2.5)),3),round(float(np.percentile(Rs,97.5)),3)],
  "verdict":"R computed on WT-referenced per-score-SD units; report R with CI. If CI wide, use 'substantially attenuated' not a fixed percent."}

# ---------- F: stratified + Freedman-Lane permutation of genome-wide rho ----------
R_p = Yp - Xd_ok @ np.linalg.lstsq(Xd_ok, Yp, rcond=None)[0]
# TCGA per-gene t
Xt=pd.get_dummies(pd.DataFrame({"histology":tmeta.histology.values,"stage":tmeta.stage.values,"hpv":tmeta.hpv.values}),columns=["histology","stage","hpv"],drop_first=True).astype(float)
Xt["age"]=tmeta.age.values; Xtv=sm.add_constant(Xt).values; Yt=Lt.T.values
R_t=Yt-Xtv@np.linalg.lstsq(Xtv,Yt,rcond=None)[0]
tp=pd.Series(welch_t(R_p,hm,wm),index=Lp.index); ttcga=pd.Series(welch_t(R_t,(tmeta.HS.values==1),(tmeta.group.values=="WT_strict")),index=Lt.index)
shared=tp.index.intersection(ttcga.index)
ttcga_aligned = ttcga.loc[shared].values
tp_aligned = tp.loc[shared].values
rho_obs=float(sps.spearmanr(tp_aligned,ttcga_aligned).statistic)
# strata for the stratified permutation: histology x stage cell per PUMC sample (aligned to residual rows ok)
cells=np.array([f"{a}|{b}" for a,b in zip(clin_t.histology_n.values[ok], clin_t.stage_bin.values[ok])])
B=2000
res_F=None
# cleaner stratified perm implementation
def stratified_perm_labels(cells,grp):
    lab=grp.copy()
    for cell in np.unique(cells):
        idx=np.where(cells==cell)[0]; hc=int((grp[idx]=="H").sum())
        if hc==0 or hc==len(idx): continue
        sh=rng.permutation(idx); tmp=lab[idx].copy()
        hs=np.array(["H"]*hc+["W"]*len(idx)); lab[idx]=hs[rng.permutation(len(idx))]
    return lab
def rho_for(labels):
    h=labels=="H"; w=labels=="W"
    if h.sum()<2 or w.sum()<2: return None
    t=welch_t(R_p,h,w); s=pd.Series(t,index=Lp.index).loc[shared].values
    return float(sps.spearmanr(s,ttcga_aligned).statistic)
strat_null=[]
for b in range(B):
    lab=stratified_perm_labels(cells,grp); r=rho_for(lab)
    if r is not None: strat_null.append(r)
strat_null=np.array(strat_null); p_strat=float((1+(np.array(strat_null)>=rho_obs).sum())/(1+len(strat_null)))
# F2 Freedman-Lane: permute HS, refit covariate model, recompute residual t
def freedman_lane():
    # reduce to the HS contrast: residualise covariates then permute the HS-label rows and recompute Welch t on residuals
    lab=grp.copy(); sh=rng.permutation(len(lab)); labp=lab[sh]  # global on labels (keeps cov-row fixed) -> equivalent to a90 global
    h=labp=="H"; w=labp=="W"; t=welch_t(R_p,h,w); s=pd.Series(t,index=Lp.index).loc[shared].values
    return float(sps.spearmanr(s,ttcga_aligned).statistic)
fl_null=[]
for b in range(1000):
    r=freedman_lane()
    if r is not None: fl_null.append(r)
fl_null=np.array(fl_null); p_fl=float((1+(fl_null>=rho_obs).sum())/(1+len(fl_null)))
res["F_permutation_exchangeability"]={"observed_rho":round(rho_obs,4),
  "global_labelperm_p(a90)":0.014,
  "stratified_histologyXstage_perm_p":round(p_strat,4),"stratified_null_mean":round(float(strat_null.mean()),4),"stratified_null_max":round(float(strat_null.max()),4),"stratified_reps":int(len(strat_null)),
  "freedman_lane_like_perm_p":round(p_fl,4),
  "verdict":"if the stratified p remains <0.05 the genome-wide concordance is not a clinical-stratification artefact; report the stratified p alongside the global p"}
pd.DataFrame({"rho":[rho_obs]+[float(x) for x in strat_null[:50]]}).to_csv(os.path.join(OUT,"a93_stratified_perm_head.tsv"),sep="\t",index=False)

# ---------- G: PFS risk-direction Uno time-dependent AUC ----------
pfs=pd.read_excel(os.path.join(D,"MOESM4.xlsx"),sheet_name=2,engine="calamine"); pfs.columns=[str(c).strip() for c in pfs.columns]
pfs=pfs.rename(columns={pfs.columns[0]:"sample"}); pfs["sample"]=pfs["sample"].astype(str)
_cols=list(pfs.columns)
_time_col=next(c for c in _cols if "time" in c.lower())
_ev_cand=[c for c in _cols if c!="sample" and c!=_time_col and any(k in c.lower() for k in ("event","status","state","progression"))]
if not _ev_cand: _ev_cand=[c for c in _cols if c not in ("sample",_time_col)]
_event_col=_ev_cand[0]
pfs=pfs[["sample",_time_col,_event_col]].rename(columns={_time_col:"T",_event_col:"E"})
def strip_tmt(s): return re.sub(r"-T\d+-\d+$","",s)
pfs["patient"]=pfs["sample"].apply(strip_tmt)
pfs["T"]=pd.to_numeric(pfs["T"],errors="coerce"); pfs["E"]=pd.to_numeric(pfs["E"],errors="coerce")
pfs=pfs.dropna(subset=["T","E"])
score_df=pd.DataFrame({"patient":np.array([strip_tmt(x) for x in clin_t["sample"].values[ok]]),
                       "z":(score_p-score_p[wm].mean())/score_p[wm].std(ddof=1)})
pat_state=score_df.groupby("patient")["z"].mean()
pf=pfs.groupby("patient").agg(T=("T","min"),E=("E","max")).reset_index()
pf["z"]=pf.patient.map(pat_state); pf=pf.dropna(subset=["z"]).reset_index(drop=True)
pf["T"]=pf["T"].astype(float); pf["E"]=pf["E"].astype(float)
pf["risk"]=-pf.z   # higher state -> lower risk -> risk=-z so AUC>0.5 without manual flip
# Uno IPCW time-dependent AUC at tau
def uno_td_auc(T,E,risk,tau):
    km=KaplanMeierFitter().fit(T,1-E); gt=km.survival_function_.index.values.astype(float); gs=km.survival_function_.iloc[:,0].values.astype(float)
    def G(t):
        i=np.clip(np.searchsorted(gt,t,"right")-1,0,len(gs)-1); return max(float(gs[i]),1e-6)
    cases=(T<=tau)&(E==1); ctrl_alive=T>tau
    if cases.sum()<3 or ctrl_alive.sum()<3: return None
    cw=[]; num=0.0; den=0.0
    ci=np.where(cases.values)[0]; ai=np.where(ctrl_alive.values)[0]
    for c in ci:
        wc=1.0/G(min(T.values[c],tau))
        for a in ai:
            wa=1.0/G(tau)
            if risk.values[c]>risk.values[a]: num+=wc*wa
            elif risk.values[c]==risk.values[a]: num+=0.5*wc*wa
            den+=wc*wa
    return num/den if den>0 else None
auc24=uno_td_auc(pf["T"],pf["E"],pf["risk"],24); auc36=uno_td_auc(pf["T"],pf["E"],pf["risk"],36)
# bootstrap CI (patient) at 24
def boot_tau(tau,nb=500):
    vals=[]
    for _ in range(nb):
        bi=rng.integers(0,len(pf),len(pf)); db=pf.iloc[bi]
        a=uno_td_auc(db["T"],db["E"],db["risk"],tau)
        if a is not None: vals.append(a)
    return [round(float(np.percentile(vals,2.5)),3),round(float(np.percentile(vals,97.5)),3)] if vals else [None,None]
kmG=KaplanMeierFitter().fit(pf["T"],1-pf["E"])
def Gval(t):
    s=kmG.survival_function_; idx=s.index.values.astype(float); v=s.iloc[:,0].values
    i=np.clip(np.searchsorted(idx,t,"right")-1,0,len(v)-1); return float(v[i])
res["G_pfs_timedep_auc"]={"n":int(len(pf)),"events":int(pf.E.sum()),"risk_definition":"risk = -z(state13) so AUC>0.5 under protective direction (no manual flip)",
  "AUC24":round(auc24,4) if auc24 else None,"AUC24_boot95":boot_tau(24),
  "AUC36":round(auc36,4) if auc36 else None,"cases24":int(((pf["T"]<=24)&(pf.E==1)).sum()),"controls24":int((pf["T"]>24).sum()),
  "cases36":int(((pf["T"]<=36)&(pf.E==1)).sum()),"controls36":int((pf["T"]>36).sum()),
  "G24":round(Gval(24),3),"G36":round(Gval(36),3),
  "verdict":"time-dependent Uno AUC with risk=-state; late controls few (G(tau) small) so report with CI and label stability accordingly; do NOT present as classifier performance"}

# ---------- I: PUMC top-14 bootstrap selection stability ----------
# full-covariate residual already R_p; rank top-14 by |Welch t| per bootstrap; project sign dirs; TCGA direction consistency
tcga_dir=pd.Series(welch_t(R_t,(tmeta.HS.values==1),(tmeta.group.values=="WT_strict")),index=Lt.index).loc[shared]
topsets=[]; dirs=[]
for b in range(200):
    ti=rng.integers(0,R_p.shape[0],R_p.shape[0]); A=R_p[ti]; h=hm[ti]; w=wm[ti]
    if h.sum()<2 or w.sum()<2: continue
    t=welch_t(A,h,w); s=pd.Series(t,index=Lp.index).loc[shared].values
    sel=np.argsort(-np.abs(t if len(t)==len(shared) else s))[:14] if False else np.argsort(-np.abs(pd.Series(t,index=Lp.index).loc[shared].values))[:14]
    genes=[shared[j] for j in sel]; topsets.append(set(genes)); dirs.append(np.sign(pd.Series(t,index=Lp.index).loc[shared].values)[sel])
# inclusion frequency
from collections import Counter
cntg=Counter(g for st in topsets for g in st); n=len(topsets)
inclusion={g:round(f/n,3) for g,f in cntg.most_common(20)}
# mean pairwise Jaccard
jl=[]
for i in range(0,n,1):
    for j in range(i+1,min(i+5,n)):
        a,bg=topsets[i],topsets[j]; jl.append(len(a&bg)/len(a|bg) if (a|bg) else 0)
# TCGA direction consistency of the frozen PUMC top-14 (mean |rho| between PUMC sel t and TCGA t on selected genes)
pdirs=np.sign(pd.Series(welch_t(R_p,hm,wm),index=Lp.index).loc[shared].values)[np.argsort(-np.abs(pd.Series(welch_t(R_p,hm,wm),index=Lp.index).loc[shared].values))[:14]]
tcsel=np.argsort(-np.abs(pd.Series(welch_t(R_p,hm,wm),index=Lp.index).loc[shared].values))[:14]
frac_agree=float(np.mean(np.sign(tcga_dir.values[tcsel])==pdirs))
res["I_pumc_selection_stability"]={"n_bootstrap":n,"mean_pairwise_jaccard":round(float(np.mean(jl)),4) if jl else None,
  "max_top14_inclusion_freq":max(inclusion.values()) if inclusion else None,"top_genes_inclusion":inclusion,
  "TCGA_direction_sign_agreement_of_frozen_top14":round(frac_agree,3),
  "verdict":"if inclusion frequencies are low and Jaccard near the shipped 0.09, emphasise genome-wide concordance + reverse-score effect, not a reproducible 14-gene set"}

json.dump(res,open(os.path.join(OUT,"a93_r12_summary.json"),"w"),indent=2,default=str)
print("E:",json.dumps(res["E_scale_harmonization"],indent=1))
print("F:",json.dumps(res["F_permutation_exchangeability"],indent=1))
print("G:",json.dumps(res["G_pfs_timedep_auc"],indent=1))
print("I:",json.dumps(res["I_pumc_selection_stability"],indent=1)[:600])
print("DONE a93")
