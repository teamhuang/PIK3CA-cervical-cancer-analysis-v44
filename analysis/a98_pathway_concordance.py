#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
a98 — PATHWAY-LEVEL cross-cohort concordance of the PIK3CA helical-associated expression state.
AGENTS.md discipline 1 (freeze claim before run) / 8 (analysis unit + scale) / 9 (standard readout)
/ 13 (domain static gate) / 15 (Pepinsky causal wording). Round-16 = author-directed scientific
reframing (NOT a retro edit of v10): does the helical phenotype reproduce as a PATHWAY / PROGRAMME
even though the 14-gene membership is unstable?

FROZEN CLAIM (set before running; do not tune to hit a target):
  H1: the helical-vs-WT transcriptional effect reproduces ACROSS COHORTS (TCGA-CESC -> PUMC) at the
      gene-set (MSigDB Hallmark) level MORE strongly than at the individual-gene level.
  PRIMARY STATISTIC: Spearman rho between TCGA and PUMC of the per-Hallmark-set mean residualised
      Welch t (adj_basic = histology+stage+HPV+age), analysis unit = patient (TCGA n=304) / tumour
      sample (PUMC sample-level) with patient-level as a bracket.
  SUCCESS: rho_pathway materially exceeds rho_gene AND its bootstrap CI excludes rho_gene, AND the
      concordance survives adding immune+stromal+purity covariates, AND is not reproduced by random
      size-matched gene sets / generic proliferation or immune-infiltration programs.
  NULL/ANTI-SUCCESS to report honestly: if rho_pathway ~ rho_gene, or collapses under purity
      adjustment, or is driven by proliferation/HPV, then the "distributed cohort-dependent state"
      reading stands and the pathway-programme claim is NOT supported.
Deterministic: seed 42, BLAS/OpenMP threads=1 before numpy import, PYTHONHASHSEED=0, sorted derived rows.
"""
import os, json, warnings
warnings.filterwarnings("ignore")
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONHASHSEED"] = "0"
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats as sps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "analysis")
D    = os.path.join(ROOT, "data", "pumc_2024_natcomm")
SEED = 42
rng  = np.random.default_rng(SEED)

HELICAL = {"p.E542K","p.E545K","p.E545D","p.E545G","p.E545A","p.E545-",
           "p.R539G","p.R539C","p.R539H","p.R11W","p.R11Q"}
KINASE  = {"p.H1047L","p.H1047R","p.H1047-","p.C420I","p.C420R","p.C420Y",
           "p.N345I","p.N345K","p.N345S","p.D566N","p.D566G","p.D566Y","p.M963","p.R93Q","p.R93W"}

# ---- a60 signature panels (reuse verbatim) for TCGA immune/stromal/epithelial purity proxies ----
IMMUNE  = ["PTPRC","CD2","CD3D","CD3E","CD8A","CD4","LCK","CSF1R","CD68","ITGAM",
           "LCP1","IKZF1","C19","CD79A","HLA-A","HLA-B","HLA-C","B2M","GZMA","PRF1","TAP1"]
IMMUNE  = [g for g in IMMUNE if g != "C19"] + ["CCL19"]
STROMAL = ["COL1A1","COL1A2","COL3A1","ACTA2","TAGLN","THY1","VIM","FAP","LUM","DCN",
           "POSTN","SPARC","FN1","MMP2"]
EPI     = ["EPCAM","CDH1","KRT5","KRT14","KRT6A","TP63","KRT7","KRT19"]

def norm(x):
    s = str(x).strip().upper() if x is not None else ""
    if s in ("", "NAN", "NONE", "UNKNOWN", "-", "NA", "/"): return "unknown"
    return s

def welch_stats(A, m1, m2):
    """Vectorised per-gene Welch t AND mean-difference effect on residual matrix A (samples x genes)."""
    a1, a2 = A[m1], A[m2]
    n1, n2 = a1.shape[0], a2.shape[0]
    eff = a1.mean(0) - a2.mean(0)
    v1 = a1.var(0, ddof=1); v2 = a2.var(0, ddof=1)
    se = np.sqrt(v1/n1 + v2/n2) + 1e-9
    return eff, eff/se

def resid(Y, X):
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    return Y - X @ beta

# ================================================================= load TCGA
meta = pd.read_csv(os.path.join(OUT, "a25_hs14_state_scores.tsv"), sep="\t")
cnt  = pd.read_csv(os.path.join(OUT, "tcga_cesc_rna_counts.tsv"), sep="\t", index_col=0)
cnt  = cnt.loc[:, cnt.isna().sum(axis=0) == 0]
cpm  = cnt / cnt.sum(axis=0) * 1e6
Lt   = np.log2(cpm + 1.0); Lt = Lt.groupby(level=0).max()
meta = meta.set_index("sample")
common_t = meta.index.intersection(Lt.columns)
Lt = Lt[common_t]; m_t = meta.loc[common_t].copy()
m_t["HS"] = (m_t["group"] == "HS").astype(int)
m_t["WT"] = (m_t["group"] == "WT_strict").astype(int)
m_t["age_z"] = (pd.to_numeric(m_t["age"], errors="coerce") - pd.to_numeric(m_t["age"], errors="coerce").mean()) / \
               (pd.to_numeric(m_t["age"], errors="coerce").std() + 1e-9)

def sig_score(L, names):
    idx = [g for g in names if g in L.index]
    sub = L.loc[idx]
    keep = sub.std(axis=1, ddof=1) > 0.02          # low-variance guard (memory rule)
    sub = sub.loc[keep]
    M = sub.values                                   # genes x samples (numpy)
    Z = (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, ddof=1, keepdims=True) + 1e-9)
    return pd.Series(Z.mean(axis=0), index=L.columns)

m_t["ImmuneScore"]  = sig_score(Lt, IMMUNE)
m_t["StromalScore"] = sig_score(Lt, STROMAL)
m_t["EpiScore"]     = sig_score(Lt, EPI)

hs_t = m_t["HS"].values.astype(bool); wt_t = m_t["WT"].values.astype(bool)
def build_design(df, cols_basic, extra=None):
    X = pd.get_dummies(df[cols_basic], columns=[c for c in cols_basic if c not in ("age_z",)],
                       drop_first=True)
    if "age_z" in cols_basic: X["age_z"] = df["age_z"].values
    X = sm.add_constant(X).astype(float)
    if extra is not None:
        for e in extra: X[e] = df[e].values
    return X.values

def tcga_pergene(extra):
    X = build_design(m_t, ["histology","stage","hpv","age_z"], extra)
    keep = ~np.isnan(X).any(axis=1)
    Xo = X[keep]
    genes = Lt.index.tolist()
    Y = Lt.values.T[keep]                          # samples x genes
    R = resid(Y, Xo)
    hsm = m_t["HS"].values.astype(bool)[keep]; wtm = m_t["WT"].values.astype(bool)[keep]
    eff, t = welch_stats(R, hsm, wtm)
    return pd.DataFrame({"gene": genes, "t": t, "eff": eff}).set_index("gene")

# ================================================================= load PUMC
clin = pd.read_excel(os.path.join(D, "MOESM4.xlsx"), sheet_name=1, engine="calamine")
clin.columns = [str(c).strip() for c in clin.columns]
clin = clin.rename(columns={"ID":"sample"}); clin["sample"] = clin["sample"].astype(str)
clin_t = clin[clin["Tumor-NAT"].astype(str).str.lower() == "tumor"].copy()
maf = pd.read_excel(os.path.join(D, "MOESM5.xlsx"), sheet_name=1, engine="calamine")
maf["Tumor_Sample_Barcode"] = maf["Tumor_Sample_Barcode"].astype(str)
pik = maf[maf["Hugo_Symbol"].astype(str).str.upper() == "PIK3CA"].copy()
pik["aa"] = pik["aaChange"].astype(str)
def classify(aa):
    if any(aa.startswith(h.rstrip("-")) or aa == h for h in HELICAL): return "H"
    if any(aa.startswith(k.rstrip("-")) for k in KINASE): return "K"
    return "O"
pik["cls"] = pik["aa"].apply(classify)
per_sample = pik.groupby("Tumor_Sample_Barcode")["cls"].apply(
    lambda s: "H" if "H" in set(s) else ("K" if "K" in set(s) else "O")).to_dict()
clin_t["pik3ca_class"] = clin_t["sample"].map(per_sample).fillna("W")

rna = pd.read_excel(os.path.join(D, "MOESM6.xlsx"), sheet_name=1, engine="calamine")
rna = rna.rename(columns={rna.columns[0]: "gene"})
rna["gene"] = rna["gene"].astype(str); rna = rna.groupby("gene").max()
avail = [s for s in clin_t["sample"] if s in rna.columns]
clin_t = clin_t[clin_t["sample"].isin(avail)].reset_index(drop=True)
clin_t["histology_n"] = clin_t["Histological Diagnosis"].apply(
    lambda x: "SCC" if "SQUAM" in norm(x) else ("ADENO" if "ADENO" in norm(x) and "SQUAM" not in norm(x) else ("ADG" if "GLAND" in norm(x) else "OTHER")))
def stage_adv(s):
    if pd.isna(s): return "unknown"
    x = str(s).strip().upper()
    if x.startswith("IV") or x.startswith("III"): return "advanced"
    if x.startswith("II") or x.startswith("I"): return "early"
    return "unknown"
clin_t["stage_bin"] = clin_t["Final Stage"].apply(stage_adv)
clin_t["hpv_n"] = clin_t["HPV"].apply(norm)
clin_t["age_n"] = pd.to_numeric(clin_t["Age Diagnosis"], errors="coerce")
clin_t["patient"] = clin_t["sample"].str.replace(r"-\d+$", "", regex=True)
# PUMC shipped purity/immune (ESTIMATE + xCell) for the confounder test
clin_t["Immune_p"] = pd.to_numeric(clin_t.get("Immune Score Estimate"), errors="coerce")
clin_t["Stroma_p"] = pd.to_numeric(clin_t.get("Stromal Score Estimate"), errors="coerce")
epicell = [c for c in clin.columns if c.strip()=="Epithelial_cells_xcell"]
clin_t["Epi_p"] = pd.to_numeric(clin[epicell[0]], errors="coerce") if epicell else np.nan

Rp = np.log2(rna + 1.0)
samples_p = clin_t["sample"].tolist()
Rp = Rp[samples_p]
expressed = (rna[samples_p] > 1).sum(axis=1) >= 0.5 * len(samples_p)
Rp = Rp.loc[expressed]

def pumc_pergene(level, extra):
    """level in {sample, patient}; extra = list of purity col names or None."""
    if level == "sample":
        ct = clin_t.copy()
    else:  # patient: keep the tumour sample with highest expression coverage / first per patient
        ct = clin_t.sort_values("sample").groupby("patient", as_index=False).first()
    X = pd.get_dummies(ct[["histology_n","stage_bin","hpv_n"]], columns=["histology_n","stage_bin","hpv_n"], drop_first=True).astype(float)
    X["age_n"] = pd.to_numeric(ct["age_n"], errors="coerce").values
    X = sm.add_constant(X)
    if extra:
        for e in extra: X[e] = pd.to_numeric(ct[e], errors="coerce").values
    keep = ~np.isnan(X.values).any(axis=1)
    Xo = X.values[keep]
    if level == "sample":
        samp = ct["sample"].values[keep]
    else:
        # map patient -> representative sample for column selection
        samp = ct["sample"].values[keep]
    Y = Rp.loc[:, list(samp)].values.T
    R = resid(Y, Xo)
    grp = ct["pik3ca_class"].values[keep]
    hsm = grp == "H"; wtm = grp == "W"
    eff, t = welch_stats(R, hsm, wtm)
    return pd.DataFrame({"gene": Rp.index.tolist(), "t": t, "eff": eff}).set_index("gene"), int(hsm.sum()), int(wtm.sum())

print("[a98] computing per-gene effects (this is the missing persisted table) ...", flush=True)
t_tcga_basic  = tcga_pergene(None)
t_tcga_purity = tcga_pergene(["ImmuneScore","StromalScore","EpiScore"])
t_pumc_s_basic, nh_s, nw_s = pumc_pergene("sample", None)
t_pumc_s_pur,   _, _       = pumc_pergene("sample", ["Immune_p","Stroma_p","Epi_p"])
t_pumc_p_basic, nh_p, nw_p = pumc_pergene("patient", None)

pergene = (t_tcga_basic[["t","eff"]].rename(columns={"t":"t_tcga","eff":"eff_tcga"})
           .join(t_tcga_purity["t"].rename("t_tcga_pur"), how="inner")
           .join(t_pumc_s_basic[["t","eff"]].rename(columns={"t":"t_pumc_s","eff":"eff_pumc_s"}), how="inner")
           .join(t_pumc_s_pur["t"].rename("t_pumc_s_pur"), how="inner")
           .join(t_pumc_p_basic["t"].rename("t_pumc_p"), how="inner"))
pergene.index.name = "gene"
pergene = pergene.sort_index()
pergene.to_csv(os.path.join(OUT, "a98_pergene_effect.tsv"), sep="\t")
print(f"[a98] aligned per-gene table: {pergene.shape[0]} shared genes; PUMC HS/WT sample={nh_s}/{nw_s} patient={nh_p}/{nw_p}", flush=True)

# ================================================================= gene-set scoring
def load_gmt(path):
    sets = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3: continue
            sets[parts[0]] = [g for g in parts[2:] if g]
    return sets
gmt = load_gmt(os.path.join(OUT, "gseapy_prerank", "gene_sets.gmt"))
names = list(gmt.keys())
HALLMARK = names[:50]                      # canonical MSigDB Hallmark = first 50

def set_mean_t(tvec, gene_sets, universe):
    """For each set, mean of per-gene t over genes present in universe; also size, analytic z."""
    tvec = tvec.reindex(sorted(universe)).dropna()
    pool = tvec.values; N = len(pool)
    gpop, vpop = pool.mean(), pool.var(ddof=1)
    rows = []
    for s in gene_sets:
        gs = sorted(set(gene_sets[s]) & set(tvec.index))
        k = len(gs)
        if k < 5: continue
        tb = tvec.loc[gs].values.mean()
        sd = np.sqrt((vpop/k) * ((N-k)/(N-1))) + 1e-9     # finite-population sd of random k-subset mean
        rows.append((s, k, tb, (tb-gpop)/sd))
    return pd.DataFrame(rows, columns=["set","k","tbar","z"]), tvec

uni = set(pergene.index)
res = {}
for lab, tcol in [("t_tcga","t_tcga"), ("t_pumc_s","t_pumc_s"), ("t_pumc_p","t_pumc_p"),
                  ("t_tcga_pur","t_tcga_pur"), ("t_pumc_s_pur","t_pumc_s_pur")]:
    df, tv = set_mean_t(pergene[tcol], gmt, uni)
    res[lab] = df.set_index("set")

def align_sets(a, b, only):
    A = res[a].reindex(only).dropna(subset=["tbar"]); B = res[b].reindex(only).dropna(subset=["tbar"])
    idx = sorted(set(A.index) & set(B.index)); return A.loc[idx], B.loc[idx]

# ---- genome-wide per-gene cross-cohort rho (baseline) ----
def gene_rho(colA, colB):
    x = pergene[colA].values; y = pergene[colB].values; ok = ~(np.isnan(x)|np.isnan(y))
    return sps.spearmanr(x[ok], y[ok]).statistic, int(ok.sum())

def boot_rho(x, y, B=2000):
    n = len(x); out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        out.append(sps.spearmanr(x[i], y[i]).statistic)
    return np.percentile(out, [2.5, 97.5])

summary = {}
summary["cohort_sizes"] = dict(tcga_HS=int(hs_t.sum()), tcga_WT=int(wt_t.sum()),
                               pumc_HS_sample=nh_s, pumc_WT_sample=nw_s,
                               pumc_HS_patient=nh_p, pumc_WT_patient=nw_p,
                               shared_genes=len(uni))

# gene-level rho
g_rho, g_n = gene_rho("t_tcga", "t_pumc_s")
summary["gene_level_rho"] = dict(rho=round(float(g_rho),4), n_genes=g_n,
                                 ci=[round(v,4) for v in boot_rho(pergene["t_tcga"].values, pergene["t_pumc_s"].values)])

# pathway-level rho (Hallmark), raw + purity-adjusted
A_s, B_s = align_sets("t_tcga", "t_pumc_s", HALLMARK)
p_rho = float(sps.spearmanr(A_s["tbar"], B_s["tbar"]).statistic)
p_ci  = boot_rho(A_s["tbar"].values, B_s["tbar"].values)
A_pu, B_pu = align_sets("t_tcga_pur", "t_pumc_s_pur", HALLMARK)
pp_rho = float(sps.spearmanr(A_pu["tbar"], B_pu["tbar"]).statistic)
A_pat, B_pat = align_sets("t_tcga", "t_pumc_p", HALLMARK)
pat_rho = float(sps.spearmanr(A_pat["tbar"], B_pat["tbar"]).statistic)
zA, zB = align_sets("t_tcga", "t_pumc_s", HALLMARK)
z_rho = float(sps.spearmanr(zA["z"], zB["z"]).statistic)
summary["hallmark_pathway_rho"] = dict(rho_setmean_t=round(p_rho,4),
                                        ci=[round(v,4) for v in p_ci], n_sets=len(A_s),
                                        rho_setmean_purity_adj=round(pp_rho,4),
                                        rho_patient_pumc=round(pat_rho,4),
                                        rho_set_z=round(z_rho,4))
summary["pathway_vs_gene_gain"] = round(p_rho - g_rho, 4)

# ---- per-set concordance: |z|>2.5 (approx 2-sided 0.0124) same sign in both cohorts ----
conc = pd.DataFrame({"k": A_s["k"], "tbar_tcga": A_s["tbar"], "z_tcga": zA["z"],
                     "tbar_pumc": B_s["tbar"], "z_pumc": zB["z"]})
conc["both_sig"] = (conc.z_tcga.abs() > 2.5) & (conc.z_pumc.abs() > 2.5)
conc["concordant_sig"] = conc.both_sig & (np.sign(conc.z_tcga) == np.sign(conc.z_pumc))
conc["z_rank_pumc_given_tcga"] = conc.z_pumc.where(conc.z_tcga.abs() > 2.5)
summary["concordant_sets"] = {s: dict(z_tcga=round(float(conc.loc[s,'z_tcga']),2),
                                       z_pumc=round(float(conc.loc[s,'z_pumc']),2),
                                       sign=int(np.sign(conc.loc[s,'z_tcga'])))
                              for s in conc[conc.concordant_sig].index}
summary["n_concordant_sig"] = int(conc.concordant_sig.sum())
summary["n_both_sig"] = int(conc.both_sig.sum())
conc.sort_values("z_tcga", key=lambda s: -s.abs()).to_csv(os.path.join(OUT, "a98_pathway_hallmark.tsv"), sep="\t")

# ---- random-set null for pathway rho (is rho_pathway above size-matched random panels?) ----
# draw 2000 random panels (sizes matched to Hallmark) and recompute cross-cohort rho
sizes = A_s["k"].values
idxmap = {g:i for i,g in enumerate(pergene.index)}
gT = pergene["t_tcga"].values; gP = pergene["t_pumc_s"].values
rand_rho = []
for _ in range(2000):
    tb_t, tb_p = [], []
    for k in sizes:
        ii = rng.choice(len(gT), size=k, replace=False)
        tb_t.append(gT[ii].mean()); tb_p.append(gP[ii].mean())
    rand_rho.append(sps.spearmanr(tb_t, tb_p).statistic)
rand_rho = np.array(rand_rho)
summary["random_panel_rho_null"] = dict(mean=round(float(np.mean(rand_rho)),4),
    sd=round(float(np.std(rand_rho, ddof=1)),4),
    pct95=round(float(np.percentile(rand_rho,95)),4),
    p_pathway_gt_null=round(float((np.sum(rand_rho >= p_rho)+1)/(len(rand_rho)+1)),4))

# ---- rival programs: proliferation / immune / HPV-like; are they driving the concordance? ----
def find_set(fragment):
    for nme in names:
        if fragment.lower() in nme.lower(): return nme
    return None
rivals = {}
for frag in ["Proliferation", "Inflammatory Response", "Interferon Gamma", "Allograft Rejection",
             "PI3K/AKT/mTOR", "Complement", "Hypoxia", "Epithelial Mesenchymal"]:
    s = find_set(frag)
    if s in A_s.index:
        rivals[s] = dict(z_tcga=round(float(conc.loc[s,'z_tcga']),2), z_pumc=round(float(conc.loc[s,'z_pumc']),2))
summary["rival_program_zs"] = rivals

# ================================================================= full 367-set sensitivity
Aall, Ball = align_sets("t_tcga", "t_pumc_s", names)
summary["full_collection_sensitivity"] = dict(rho_setmean_t=round(float(sps.spearmanr(Aall["tbar"], Ball["tbar"]).statistic),4), n_sets=len(Aall))

json.dump(summary, open(os.path.join(OUT, "a98_summary.json"), "w"), indent=2)
print("\n===== A98 HEADLINE =====", flush=True)
print(f"gene-level rho(TCGA,PUMC-sample) = {g_rho:.4f} CI {summary['gene_level_rho']['ci']} over {g_n} genes", flush=True)
print(f"HALLMARK pathway rho (set-mean t) = {p_rho:.4f} CI {summary['hallmark_pathway_rho']['ci']}  -> gain over gene rho = {p_rho-g_rho:+.4f}", flush=True)
print(f"HALLMARK pathway rho purity-adj    = {pp_rho:.4f}; PUMC-patient = {pat_rho:.4f}; set-z rho = {z_rho:.4f}", flush=True)
print(f"random-panel null rho mean={summary['random_panel_rho_null']['mean']:.4f} sd={summary['random_panel_rho_null']['sd']:.4f} p(pathway>null)={summary['random_panel_rho_null']['p_pathway_gt_null']:.4f}", flush=True)
print(f"concordant-significant Hallmark sets (|z|>2.5 both, same sign) = {summary['n_concordant_sig']}: {list(summary['concordant_sets'].keys())}", flush=True)
print("rival program z:", json.dumps(rivals), flush=True)
print("full 367-set sensitivity rho:", summary["full_collection_sensitivity"], flush=True)
