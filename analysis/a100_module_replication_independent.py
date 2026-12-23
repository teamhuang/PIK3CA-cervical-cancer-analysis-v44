#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
a100 — CONFIRMATION probe for a99 (Round-17, author-directed reframe = Route A decisive test).
v11 CANDIDATE. NOT in PIPELINE(=51). MUST NOT touch frozen v10. Deterministic: seed 42, BLAS/OpenMP
threads=1 BEFORE numpy import, PYTHONHASHSEED=0, all derived rows sorted. Purpose: settle whether the
helical-associated expression state is an ORGANISED, reproducible co-expression PROGRAMME or a
distributed / cohort-dependent expression state. This is the make-or-break analysis for the Round-16
caveat.

WHAT a99 GOT WEAK (fixed here):
  (i)  a99 built modules ONCE in TCGA then PROJECTED the same gene lists onto PUMC -> the cross-module
       rho inherits the shared gene set, which can inflate cross-cohort concordance.
  (ii) a99's null sampled INDEPENDENT random genes of matched size -> does NOT preserve the inter-gene
       correlation that real co-expressed modules carry, so its p is not defensible.
  (iii) pathway-level was scored with a bespoke set-mean Welch t, not the field-standard ranked-GSEA NES.

FIXES:
  a100-A  PER-COHORT INDEPENDENT modules: TCGA builds its own modules from TCGA residualised HVG
          profiles; PUMC builds its OWN modules from PUMC residualised HVG profiles. Concordance is read
          over best-Jaccard-matched module PAIRS (gene composition chosen independently in each cohort).
  a100-B  CORRELATION-PRESERVING LABEL-PERMUTATION null (B=2000): modules are FIXED (built once from real
          co-expression, independent of genotype); we permute HS/WT labels WITHIN each cohort (same counts)
          and INDEPENDENTLY across the two cohorts, recompute every module eigengene helical t, recompute
          the cross-module rho. Under the null the two cohorts' module-t vectors are independent noise
          (rho -> 0) yet inter-gene correlation + module architecture + gene-set overlap are all preserved.
          p = one-sided (observed >= null). This replaces a99's independent-gene null.
  a100-C  fgsea / ranked-GSEA NES cross-cohort (gseapy.prerank, seed-fixed): Hallmark sets (first 50 of the
          local GMT), rank metric = per-gene residualised helical-vs-WT Welch t; NES concordance + FDR-significant
          concordant sets, raw and purity-adjusted. Replaces set-mean t.

FROZEN CLAIM + DECISION RULE (written before any run; do NOT tune endpoints to hit a target):
  H2-strict: the helical effect replicates across cohorts as an ORGANISED co-expression programme.
  PRIMARY: rho_ind = Spearman over matched (TCGA-own, PUMC-own) module pairs of the module-eigengene helical t.
  "UPGRADE a99's suggestive 0.575 to a defensible organised distributed PROGRAMME" holds ONLY IF ALL of:
     (1) label-perm p(rho_ind) < 0.05 AND p(rho_ind) stays < 0.05 after PUMC purity/immune adjustment;
     (2) rho_ind EXCEEDS the genome-wide per-gene baseline rho_gene~0.33 (bootstrap CI of module rho clears it);
     (3) at least ONE discrete module replicates: a matched pair with |t|>2.5 in BOTH cohorts, same sign
         (raw AND after purity adjustment) -- i.e. a specific testable programme, not only an aggregate tilt;
     (4) ranked-GSEA NES: >=1 Hallmark set FDR-significant in both cohorts with concordant NES sign.
  If independent-module construction collapses rho_ind vs a99's projected value, OR purity adjustment kills
  (1), OR (3)/(4) show no discrete reproducible unit -> the DISTRIBUTED / cohort-dependent reading STANDS and
  the pathway-programme reframe is NOT supported. Report honestly, incl. anti-success. Do not cherry-pick.
"""
import os, json, warnings
warnings.filterwarnings("ignore")
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONHASHSEED"] = "0"
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats as sps
from sklearn.cluster import AgglomerativeClustering

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "analysis")
D    = os.path.join(ROOT, "data", "pumc_2024_natcomm")
SEED = 42; rng = np.random.default_rng(SEED)
B    = 2000; NMOD = 25; NHVG = 2500; MINOV = 10; MINMOD = 20

HELICAL = {"p.E542K","p.E545K","p.E545D","p.E545G","p.E545A","p.E545-",
           "p.R539G","p.R539C","p.R539H","p.R11W","p.R11Q"}
KINASE  = {"p.H1047L","p.H1047R","p.H1047-","p.C420I","p.C420R","p.C420Y",
           "p.N345I","p.N345K","p.N345S","p.D566N","p.D566G","p.D566Y","p.M963","p.R93Q","p.R93W"}

def norm(x):
    s = str(x).strip().upper() if x is not None else ""
    return "unknown" if s in ("","NAN","NONE","UNKNOWN","-","NA","/") else s
def resid(Y, X):
    return Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
def module_eigengene(Ymat, col_idx):
    """Ymat samples x genes (residualised). eigengene = mean of standardised module genes /sqrt(k)."""
    S = Ymat[:, col_idx]
    S = (S - S.mean(0)) / (S.std(0) + 1e-9)
    return S.mean(1) / np.sqrt(len(col_idx))
def ols_t_multi(E, hs, Xbase):
    """Vectorised: t of the group coefficient for every column of E (samples x modules), design=[hs, Xbase]."""
    Dm = np.column_stack([hs.astype(float), Xbase])
    n, p = Dm.shape
    DtD = Dm.T @ Dm
    DtD_i = np.linalg.pinv(DtD)
    beta = DtD_i @ (Dm.T @ E)           # p x M
    r = E - Dm @ beta                   # n x M
    dof = max(n - p, 1)
    s2 = (r * r).sum(0) / dof           # M
    p11 = DtD_i[0, 0]
    se = np.sqrt(np.maximum(s2 * p11, 0) + 1e-12)
    return beta[0] / se
def spearman_paired(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 4: return np.nan, int(ok.sum())
    return float(sps.spearmanr(x[ok], y[ok]).statistic), int(ok.sum())
def boot_rho(x, y, Bn=2000):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = len(x); out = []
    for _ in range(Bn):
        i = rng.integers(0, n, n)
        out.append(sps.spearmanr(x[i], y[i]).statistic)
    return [round(float(v), 4) for v in np.percentile(out, [2.5, 97.5])]

# ==================================================================== TCGA load
perg = pd.read_csv(os.path.join(OUT, "a98_pergene_effect.tsv"), sep="\t", index_col=0).sort_index()
meta = pd.read_csv(os.path.join(OUT, "a25_hs14_state_scores.tsv"), sep="\t").set_index("sample")
cnt  = pd.read_csv(os.path.join(OUT, "tcga_cesc_rna_counts.tsv"), sep="\t", index_col=0)
cnt  = cnt.loc[:, cnt.isna().sum(axis=0) == 0]
Lt = np.log2(cnt / cnt.sum(axis=0) * 1e6 + 1.0); Lt = Lt.groupby(level=0).max()
common = meta.index.intersection(Lt.columns); Lt = Lt[common]; m = meta.loc[common].copy()
m["HS"] = (m["group"] == "HS").astype(int)
age = pd.to_numeric(m["age"], errors="coerce")
m["age_z"] = (age - age.mean()) / (age.std() + 1e-9)
Xt_base = sm.add_constant(pd.get_dummies(m[["histology","stage","hpv"]],
          columns=["histology","stage","hpv"], drop_first=True).astype(float)
          .assign(age_z=m["age_z"].values)).values
Lt = Lt.loc[Lt.index.intersection(perg.index)]          # restrict to shared universe
var_t = Lt.var(axis=1, ddof=1)
hvg_t = list(var_t.sort_values(ascending=False).head(NHVG).index)
ok_t = ~np.isnan(Xt_base).any(axis=1)
Yt = resid(Lt.loc[hvg_t].values.T, Xt_base)[ok_t]        # samples x hvg
Xt_ok = Xt_base[ok_t]
hs_t = m["HS"].values.astype(float)[ok_t]
Gt = Yt.T
Gt_s = (Gt - Gt.mean(1, keepdims=True)) / (Gt.std(1, keepdims=True) + 1e-9)
lab_t = AgglomerativeClustering(n_clusters=NMOD, linkage="ward").fit_predict(Gt_s)
hvg_idx_t = {g: i for i, g in enumerate(hvg_t)}
mods_t = {}
for i in range(NMOD):
    glist = sorted([hvg_t[j] for j in np.where(lab_t == i)[0]])
    if len(glist) >= MINMOD: mods_t[i] = glist

# ==================================================================== PUMC load (own modules)
clin = pd.read_excel(os.path.join(D, "MOESM4.xlsx"), sheet_name=1, engine="calamine")
clin.columns = [str(c).strip() for c in clin.columns]
clin = clin.rename(columns={"ID": "sample"}); clin["sample"] = clin["sample"].astype(str)
ct = clin[clin["Tumor-NAT"].astype(str).str.lower() == "tumor"].copy()
maf = pd.read_excel(os.path.join(D, "MOESM5.xlsx"), sheet_name=1, engine="calamine")
maf["Tumor_Sample_Barcode"] = maf["Tumor_Sample_Barcode"].astype(str)
pik = maf[maf["Hugo_Symbol"].astype(str).str.upper() == "PIK3CA"].copy(); pik["aa"] = pik["aaChange"].astype(str)
def cls(aa):
    if any(aa.startswith(h.rstrip("-")) or aa == h for h in HELICAL): return "H"
    if any(aa.startswith(k.rstrip("-")) for k in KINASE): return "K"
    return "O"
pik["c"] = pik["aa"].apply(cls)
ps = pik.groupby("Tumor_Sample_Barcode")["c"].apply(
    lambda s: "H" if "H" in set(s) else ("K" if "K" in set(s) else "O")).to_dict()
ct["pk"] = ct["sample"].map(ps).fillna("W")
ct["histology_n"] = ct["Histological Diagnosis"].apply(
    lambda x: "SCC" if "SQUAM" in norm(x) else ("ADENO" if "ADENO" in norm(x) and "SQUAM" not in norm(x) else ("ADG" if "GLAND" in norm(x) else "OTHER")))
def stg(s):
    if pd.isna(s): return "unknown"
    x = str(s).strip().upper()
    if x.startswith("IV") or x.startswith("III"): return "advanced"
    if x.startswith("II") or x.startswith("I"): return "early"
    return "unknown"
ct["stage_bin"] = ct["Final Stage"].apply(stg); ct["hpv_n"] = ct["HPV"].apply(norm)
ct["age_n"] = pd.to_numeric(ct["Age Diagnosis"], errors="coerce")
ct["Immune_p"] = pd.to_numeric(ct.get("Immune Score Estimate"), errors="coerce")
ct["Stroma_p"] = pd.to_numeric(ct.get("Stromal Score Estimate"), errors="coerce")
epic = [c for c in clin.columns if c.strip() == "Epithelial_cells_xcell"]
ct["Epi_p"] = pd.to_numeric(clin[epic[0]], errors="coerce").reindex(ct.index).values if epic else np.nan

rna = pd.read_excel(os.path.join(D, "MOESM6.xlsx"), sheet_name=1, engine="calamine")
rna = rna.rename(columns={rna.columns[0]: "gene"}); rna["gene"] = rna["gene"].astype(str); rna = rna.groupby("gene").max()
samples_p = [s for s in ct["sample"] if s in rna.columns]; ct = ct[ct["sample"].isin(samples_p)].reset_index(drop=True)
Ln = np.log2(rna[samples_p] + 1.0)
expressed = (rna[samples_p] > 1).sum(axis=1) >= 0.5 * len(samples_p)
Ln = Ln.loc[expressed]; Ln = Ln.loc[Ln.notna().all(axis=1)].astype(float)
Xp_base = sm.add_constant(pd.get_dummies(ct[["histology_n","stage_bin","hpv_n"]],
          columns=["histology_n","stage_bin","hpv_n"], drop_first=True).astype(float)
          .assign(age_n=ct["age_n"].values)).values
ok_p = ~np.isnan(Xp_base).any(axis=1)
Xp_ok = Xp_base[ok_p]
samp_ok = ct["sample"].values[ok_p]
Ln_shared = Ln.loc[Ln.index.intersection(perg.index)]                 # restrict to shared universe
Yp = resid(Ln_shared[samp_ok].values.T, Xp_ok)                        # samples x shared(PUMC) genes
hs_p = (ct["pk"].values[ok_p] == "H").astype(float)
# PUMC HVG among its own shared genes -> its OWN modules
var_p = Ln_shared.loc[:, samp_ok].var(axis=1, ddof=1)
hvg_p = list(var_p.sort_values(ascending=False).head(NHVG).index)
hvg_p = [g for g in hvg_p if g in Ln_shared.index]
Yp_h = resid(Ln_shared.loc[hvg_p][samp_ok].values.T, Xp_ok)           # samples x pumc-hvg
Gp = Yp_h.T
Gp_s = (Gp - Gp.mean(1, keepdims=True)) / (Gp.std(1, keepdims=True) + 1e-9)
lab_p = AgglomerativeClustering(n_clusters=NMOD, linkage="ward").fit_predict(Gp_s)
hvg_idx_p = {g: i for i, g in enumerate(hvg_p)}
mods_p = {}
for i in range(NMOD):
    glist = sorted([hvg_p[j] for j in np.where(lab_p == i)[0]])
    if len(glist) >= MINMOD: mods_p[i] = glist

# purity-adjusted PUMC design (immune+stroma+epithelial added)
Xp_pur = np.column_stack([Xp_base, ct["Immune_p"].values, ct["Stroma_p"].values, ct["Epi_p"].values])
ok_pp = ~np.isnan(Xp_pur).any(axis=1)
Xp_pur_ok = Xp_pur[ok_pp]
samp_ok2 = ct["sample"].values[ok_pp]
hs_p2 = (ct["pk"].values[ok_pp] == "H").astype(float)

print(f"[a100] TCGA n={len(hs_t)} HS+={int(hs_t.sum())}; PUMC n={len(hs_p)} H+={int(hs_p.sum())}", flush=True)
print(f"[a100] modules built independently: TCGA={len(mods_t)} ({sum(len(v) for v in mods_t.values())} genes), "
      f"PUMC={len(mods_p)} ({sum(len(v) for v in mods_p.values())} genes)", flush=True)

# ---- observed module-eigengene t, each cohort on its own modules ----
Eig_t = np.column_stack([module_eigengene(Yt, [hvg_idx_t[g] for g in mods_t[i]]) for i in mods_t])
t_t = ols_t_multi(Eig_t, hs_t, Xt_ok)                                   # per TCGA module
key_p = list(mods_p.keys())
Eig_p = np.column_stack([module_eigengene(Yp_h, [hvg_idx_p[g] for g in mods_p[i]]) for i in key_p])
t_p = ols_t_multi(Eig_p, hs_p, Xp_ok)
# purity-adjusted PUMC t on its OWN modules
Eig_p2 = np.column_stack([module_eigengene(resid(Ln_shared.loc[hvg_p][samp_ok2].values.T, Xp_pur_ok),
                      [hvg_idx_p[g] for g in mods_p[i]]) for i in key_p])
t_p_pur = ols_t_multi(Eig_p2, hs_p2, Xp_pur_ok)

# ---- best-Jaccard matched pairs (composition chosen independently in each cohort) ----
pairs = []
for ti in mods_t:
    A = set(mods_t[ti]); best = None; bj = -1; bover = 0
    for pi in key_p:
        Bg = set(mods_p[pi]); inter = len(A & Bg); union = len(A | Bg)
        j = inter / union if union else 0.0
        if j > bj: bj, best, bover = j, pi, inter
    if best is not None and bover >= MINOV:
        pairs.append((ti, best, bj, bover))
pairs.sort()
idx_map_t = {ti: k for k, ti in enumerate(mods_t)}
idx_map_p = {pi: k for k, pi in enumerate(key_p)}
t_ind_t = np.array([t_t[idx_map_t[a]] for a, b, j, o in pairs])
t_ind_p = np.array([t_p[idx_map_p[b]] for a, b, j, o in pairs])
t_ind_ppu = np.array([t_p_pur[idx_map_p[b]] for a, b, j, o in pairs])
rho_ind, npair = spearman_paired(t_ind_t, t_ind_p)
rho_ind_pur, _ = spearman_paired(t_ind_t, t_ind_ppu)
sig_ind = [(a, b) for (a, b, j, o), ta, tb in zip(pairs, t_ind_t, t_ind_p)
           if abs(ta) > 2.5 and abs(tb) > 2.5 and np.sign(ta) == np.sign(tb)]
sig_ind_pur = [(a, b) for (a, b, j, o), ta, tb in zip(pairs, t_ind_t, t_ind_ppu)
               if abs(ta) > 2.5 and abs(tb) > 2.5 and np.sign(ta) == np.sign(tb)]

# ---- a99-style PROJECTED modules (TCGA lists scored in PUMC), for re-anchoring ----
def t_from_eig(E, hs_vec, Xb):
    tt = np.full(E.shape[1], np.nan)
    for k in range(E.shape[1]):
        col = E[:, k]
        if np.all(np.isnan(col)): continue
        tt[k] = ols_t_multi(col[:, None], hs_vec, Xb)[0]
    return tt
proj_idx = []
for ti in mods_t:
    A = set(mods_t[ti])
    proj_idx.append([i for i, g in enumerate(hvg_p) if g in A])
Yp_pur_res = resid(Ln_shared.loc[hvg_p][samp_ok2].values.T, Xp_pur_ok)
Eig_proj     = np.column_stack([module_eigengene(Yp_h, c) if len(c) >= MINOV else np.full(len(samp_ok), np.nan) for c in proj_idx])
Eig_proj_pur = np.column_stack([module_eigengene(Yp_pur_res, c) if len(c) >= MINOV else np.full(len(samp_ok2), np.nan) for c in proj_idx])
t_proj      = t_from_eig(Eig_proj, hs_p, Xp_ok)
t_proj_pur  = t_from_eig(Eig_proj_pur, hs_p2, Xp_pur_ok)
rho_proj, nproj = spearman_paired(t_t, t_proj)
rho_proj_pur, _ = spearman_paired(t_t, t_proj_pur)

# ==================================================================== label-permutation nulls
# modules fixed (built once); permute HS/WT in TCGA and H/W in PUMC INDEPENDENTLY, recompute module t, rho.
def perm_labels(hs_vec, size):
    return hs_vec[rng.permutation(len(hs_vec))]
null_ind, null_ind_pur, null_proj = [], [], []
for _ in range(B):
    hs_tp  = perm_labels(hs_t, len(hs_t))
    hs_pp  = perm_labels(hs_p, len(hs_p))
    hs_pp2 = perm_labels(hs_p2, len(hs_p2))
    ttp  = ols_t_multi(Eig_t, hs_tp, Xt_ok)
    tpp  = ols_t_multi(Eig_p, hs_pp, Xp_ok)
    tppu = ols_t_multi(Eig_p2, hs_pp2, Xp_pur_ok)
    a_t  = np.array([ttp[idx_map_t[a]] for a, b, j, o in pairs])
    ri,  _ = spearman_paired(a_t, np.array([tpp[idx_map_p[b]]  for a, b, j, o in pairs]))
    rip, _ = spearman_paired(a_t, np.array([tppu[idx_map_p[b]] for a, b, j, o in pairs]))
    rp,  _ = spearman_paired(ttp, t_from_eig(Eig_proj, hs_pp, Xp_ok))
    null_ind.append(ri); null_ind_pur.append(rip); null_proj.append(rp)
null_ind = np.array(null_ind); null_ind_pur = np.array(null_ind_pur); null_proj = np.array(null_proj)
def pval(obs, arr):
    arr = arr[~np.isnan(arr)]
    return float((1 + (arr >= obs).sum()) / (1 + len(arr))), float(arr.mean()), float(np.percentile(arr, 95)), len(arr)
p_ind, nm_ind, p95_ind, nn_ind = pval(rho_ind, null_ind)
p_ind_pur, nm_ind_pur, p95_ind_pur, _ = pval(rho_ind_pur, null_ind_pur)
p_proj, nm_proj, p95_proj, _ = pval(rho_proj, null_proj)

# genome-wide per-gene baseline rho (a90=0.33) for the module-vs-gene gain test
gx = perg["t_tcga"].values; gp = perg["t_pumc_s"].values
gok = ~(np.isnan(gx) | np.isnan(gp))
rho_gene, ngene = spearman_paired(gx[gok], gp[gok])
gene_ci = boot_rho(gx[gok], gp[gok], Bn=1000)
mod_ci_ind = boot_rho(t_ind_t, t_ind_p, Bn=2000)

# ==================================================================== ranked-GSEA NES cross-cohort
import gseapy
def load_gmt(path, n=None):
    s = {}
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) < 3: continue
        s[p[0]] = [g for g in p[2:] if g]
        if n and len(s) >= n: break
    return s
HALL = load_gmt(os.path.join(OUT, "gseapy_prerank", "gene_sets.gmt"), 50)
def nes_col(tcol):
    r = perg[tcol].sort_index().dropna()
    rdf = pd.DataFrame({"gene": r.index.values, "score": r.values})
    pr = gseapy.prerank(rnk=rdf, gene_sets=HALL, min_size=15, max_size=800,
                        permutations=1000, seed=SEED, threads=1, outdir=None, no_plot=True)
    res = pr.res2d[["Term", "NES", "FDR q-val", "NOM p-val"]].copy()
    res["FDR q-val"] = pd.to_numeric(res["FDR q-val"], errors="coerce")
    return res.set_index("Term").sort_index()
nes_t  = nes_col("t_tcga")
nes_p  = nes_col("t_pumc_s")
nes_pp = nes_col("t_pumc_s_pur")
common_sets = sorted(set(nes_t.index) & set(nes_p.index))
NES = nes_t.loc[common_sets, ["NES", "FDR q-val"]].rename(columns={"NES": "NES_t", "FDR q-val": "FDR_t"}).join(
      nes_p.loc[common_sets, ["NES", "FDR q-val"]].rename(columns={"NES": "NES_p", "FDR q-val": "FDR_p"})).join(
      nes_pp.loc[list(common_sets), ["NES", "FDR q-val"]].rename(columns={"NES": "NES_p_pur", "FDR q-val": "FDR_p_pur"}))
for _c in ["NES_t", "FDR_t", "NES_p", "FDR_p", "NES_p_pur", "FDR_p_pur"]:
    NES[_c] = pd.to_numeric(NES[_c], errors="coerce")
rho_nes, n_nes = spearman_paired(NES["NES_t"].values, NES["NES_p"].values)
nes_ci = boot_rho(NES["NES_t"].values, NES["NES_p"].values, Bn=1000)
nes_sig = NES[(NES.FDR_t < 0.05) & (NES.FDR_p < 0.05) & (np.sign(NES.NES_t) == np.sign(NES.NES_p))]
nes_sig25 = NES[(NES.FDR_t < 0.25) & (NES.FDR_p < 0.25) & (np.sign(NES.NES_t) == np.sign(NES.NES_p))]
NES.round(4).to_csv(os.path.join(OUT, "a100_gsea_nes.tsv"), sep="\t")

# ---- label-perm null for NES rho (permute per-gene t within cohort by permuting labels) is heavy;
#      instead use rank-preserving gene-set null is not needed: NES rho significance via bootstrap CI +
#      comparison against genome-wide rho_gene; report both. ----

# persist pair-level table
pd.DataFrame(pairs, columns=["mod_tcga", "mod_pumc", "jaccard", "overlap_n"]).assign(
    t_tcga=[t_t[idx_map_t[a]] for a, b, j, o in pairs],
    t_pumc=[t_p[idx_map_p[b]] for a, b, j, o in pairs],
    t_pumc_pur=[t_p_pur[idx_map_p[b]] for a, b, j, o in pairs]
).round(4).to_csv(os.path.join(OUT, "a100_module_pairs.tsv"), sep="\t")

summary = dict(
    seed=SEED, B=B, NMOD=NMOD, NHVG=NHVG, MINOV=MINOV, MINMOD=MINMOD,
    cohort=dict(tcga_n=int(len(hs_t)), tcga_HS=int(hs_t.sum()), pumc_n=int(len(hs_p)), pumc_H=int(hs_p.sum())),
    modules=dict(tcga_own=len(mods_t), pumc_own=len(mods_p), matched_pairs=int(npair)),
    gene_level=dict(rho=round(float(rho_gene), 4), n_genes=ngene, ci=gene_ci),
    independent_modules=dict(rho_ind=round(float(rho_ind), 4), ci=mod_ci_ind,
        labelperm_p=round(p_ind, 4), null_mean=round(nm_ind, 4), null_p95=round(p95_ind, 4), null_n=int(nn_ind),
        rho_ind_purity=round(float(rho_ind_pur), 4), labelperm_p_purity=round(p_ind_pur, 4), null_mean_purity=round(nm_ind_pur, 4),
        n_discordant_repl_sig=int(len(sig_ind)), n_discordant_repl_sig_purity=int(len(sig_ind_pur)),
        max_abs_t_tcga=round(float(np.nanmax(np.abs(t_ind_t))), 3), max_abs_t_pumc=round(float(np.nanmax(np.abs(t_ind_p))), 3)),
    projected_reanchor=dict(rho_proj=round(float(rho_proj), 4), labelperm_p=round(p_proj, 4),
        null_mean=round(nm_proj, 4), rho_proj_purity=round(float(rho_proj_pur), 4)),
    gain_ind_minus_gene=round(float(rho_ind) - float(rho_gene), 4),
    gsea_nes=dict(rho_NES=round(float(rho_nes), 4), n_sets=int(n_nes), ci=nes_ci,
        n_concordant_FDR05=int(len(nes_sig)), n_concordant_FDR25=int(len(nes_sig25)),
        concordant_FDR05_sets=list(nes_sig.index), top_shared=[(s, round(float(NES.loc[s,'NES_t']),2), round(float(NES.loc[s,'NES_p']),2)) for s in NES.reindex(NES[["NES_t","NES_p"]].abs().min(axis=1).sort_values(ascending=False).index)[:5].index])
)
# frozen decision rule evaluation
cond1 = (p_ind < 0.05) and (p_ind_pur < 0.05)
cond2 = (mod_ci_ind[0] > rho_gene)   # module rho CI lower bound exceeds genome-wide baseline
cond3 = len(sig_ind) >= 1 and len(sig_ind_pur) >= 1
cond4 = len(nes_sig) >= 1
upgrade = bool(cond1 and cond2 and cond3 and cond4)
summary["decision"] = dict(
    cond1_labelperm_sig_and_purity=cond1, cond2_beats_gene_baseline=cond2,
    cond3_discrete_module_repl=cond3, cond4_nes_concordant=cond4,
    ORGANISED_PROGRAMME_UPGRADE_SUPPORTED=upgrade,
    reading=("organised distributed programme (weak positive)" if upgrade
             else "DISTRIBUTED / cohort-dependent state; pathway-programme reframe NOT supported"))
json.dump(summary, open(os.path.join(OUT, "a100_summary.json"), "w"), indent=2)

print("\n===== A100 CONFIRMATION HEADLINE =====", flush=True)
print(f"genome-wide per-gene rho = {rho_gene:.4f} CI {gene_ci}  (n={ngene})", flush=True)
print(f"[INDEPENDENT modules] matched pairs={npair}; rho_ind={rho_ind:.4f} CI {mod_ci_ind} "
      f"| label-perm p={p_ind:.4f} (null mean {nm_ind:.3f}, p95 {p95_ind:.3f})", flush=True)
print(f"    purity-adjusted: rho={rho_ind_pur:.4f} label-perm p={p_ind_pur:.4f} (null mean {nm_ind_pur:.3f})", flush=True)
print(f"    discrete modules significant+concordant (both |t|>2.5): raw={len(sig_ind)} purity={len(sig_ind_pur)} "
      f"| max|t| TCGA={np.nanmax(np.abs(t_ind_t)):.2f} PUMC={np.nanmax(np.abs(t_ind_p)):.2f}", flush=True)
print(f"[PROJECTED re-anchor] rho_proj={rho_proj:.4f} label-perm p={p_proj:.4f} (null mean {nm_proj:.3f}); "
      f"purity rho={rho_proj_pur:.4f}", flush=True)
print(f"[ranked-GSEA NES] Hallmark rho_NES={rho_nes:.4f} CI {nes_ci} (n={n_nes} sets); "
      f"concordant FDR<0.05 both={len(nes_sig)} FDR<0.25 both={len(nes_sig25)} {list(nes_sig.index)}", flush=True)
print(f"    gain(independent-module rho - gene rho) = {rho_ind - rho_gene:+.4f}", flush=True)
print(f"DECISION: cond1={cond1} cond2={cond2} cond3={cond3} cond4={cond4} -> "
      f"UPGRADE_SUPPORTED={upgrade} :: {summary['decision']['reading']}", flush=True)
