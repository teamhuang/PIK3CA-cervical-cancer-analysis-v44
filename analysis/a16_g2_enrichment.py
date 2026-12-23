#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analysis 16 (G2 reinforcement): functional annotation of the frozen
TCGA-HS-state v1 15-gene signature.

  1. Freeze signature from analysis/meta_hs_expression.tsv
     (filter: FDR_meta<0.05 AND beta_meta>0) -> analysis/TCGA-HS-state_v1.tsv
  2. ORA via Enrichr (gseapy.enrichr): Hallmark / GO-BP / KEGG / Reactome
  3. Context: genome-wide prerank (rank metric = meta z) on Hallmark + KEGG
Outputs: analysis/TCGA-HS-state_v1.tsv, analysis/g2_enrichment_ora_*.tsv,
         analysis/g2_prerank_hs_state.tsv, analysis/gseapy_prerank/
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
META = os.path.join(OUT, "meta_hs_expression.tsv")
PK = os.path.join(OUT, "gseapy_prerank")


def main():
    df = pd.read_csv(META, sep="\t")
    df = df[df["gene"].astype(str).str.len() > 0].copy()
    sig = df[(df["FDR_meta"] < 0.05) & (df["beta_meta"] > 0)].copy()
    sig = sig.sort_values("FDR_meta")
    sig.insert(0, "rank_in_signature", range(1, len(sig) + 1))
    sig.to_csv(os.path.join(OUT, "TCGA-HS-state_v1.tsv"), sep="\t", index=False)
    genes = sig["gene"].tolist()
    print(f"TCGA-HS-state v1 frozen: {len(genes)} genes")
    print("  " + ", ".join(genes))

    import gseapy
    libs = ["MSigDB_Hallmark_2020", "GO_Biological_Process_2023",
            "KEGG_2021_Human", "Reactome_2022"]
    for lib in libs:
        try:
            enr = gseapy.enrichr(gene_list=genes, gene_sets=lib,
                                 organism="human", outdir=None, cutoff=1.0)
            e = enr.results
            e.to_csv(os.path.join(OUT, f"g2_enrichment_ora_{lib}.tsv"),
                     sep="\t", index=False)
            top = e[e["Adjusted P-value"] < 0.10].head(8)
            print(f"\n== ORA {lib} (FDR<0.10) ==")
            if top.empty:
                print("  none at FDR<0.10; top-3 by adj-p:")
                top = e.nsmallest(3, "Adjusted P-value")
            for _, r in top.iterrows():
                print(f"  {r['Term'][:58]:58s} Ovlp={r['Overlap']} "
                      f"p_adj={r['Adjusted P-value']:.4g}")
        except Exception as exc:
            print(f"[ORA {lib}] failed: {exc}")

    # genome-wide prerank context (meta z as ranking metric)
    rnk = (df[["gene", "z"]].dropna()
           .drop_duplicates("gene")
           .query("not gene.str.startswith('ENSG')", engine="python"))
    rnk = rnk.groupby("gene", as_index=False)["z"].first()
    os.makedirs(PK, exist_ok=True)
    try:
        pr = gseapy.prerank(rnk=rnk, gene_sets=["MSigDB_Hallmark_2020",
                                                "KEGG_2021_Human"],
                            outdir=PK, min_size=5, max_size=800,
                            threads=4, verbose=False)
        res = pr.res2d.sort_values("FDR q-val")
        res.to_csv(os.path.join(OUT, "g2_prerank_hs_state.tsv"),
                   sep="\t", index=False)
        print("\n== prerank (meta z) top12 | NES>0 = higher in HS ==")
        for _, r in res.head(12).iterrows():
            print(f"  NES={float(r['NES']):+.2f} FDR={float(r['FDR q-val']):.3f} "
                  f"{r['Term'][:55]}")
    except Exception as exc:
        print(f"[prerank] failed: {exc}")


if __name__ == "__main__":
    main()
