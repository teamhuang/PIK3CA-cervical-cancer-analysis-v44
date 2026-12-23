# PIK3CA analysis notes, revision v44

This source-only snapshot includes the harmonised analyses and numerical verification used in the manuscript. No patient-level source data are included. Historical scripts are retained to document the discovery and designation history.

Run from a separate project root with Python 3.10 and the recorded package versions. Restore permitted source data and historical intermediate files at the paths in input_manifest.json. Consult each script for additional inputs. Some upstream historical files and source downloads require separate preparation and permission. The manifest is an inventory of key inputs, not a complete dependency lock.

Analysis order after historical inputs are available

1. run_v38.py and extra_v38.py generate the panel-excluded PC controls, rank overlaps, protein controls and specification family. They use fixed random seeds.
2. biology_v38.py generates enrichment and PUMC survival sensitivity results. The PUMC primary survival model has age and histology only. The extended model uses the binary advanced-stage variable.
3. analysis_v39.py generates exploratory common-loading transfer, rank tests and patient-level protein sensitivities. pfi_v39.py generates exploratory TCGA PFI.
4. postprocess_v39.py combines the derived outputs. verify_headlines_v40.py and verify_independent_v41.py check numerical summaries. The latter reconstructs effects and rank correlations from source matrices and uses archived permutation draws.

Stage handling

analyze_v37.py defines the canonical early, advanced and unknown mapping, including already-normalised values. crossomic_v37.py applies it before design matrices are created. The v38 specification, PC control and protein control scripts use those designs. The v39 analyses use the same canonical mapping. Historical protein_v37.py results with collapsed stage categories are not used for the reported protein contrasts. TCGA PFI uses source stage categories as categorical covariates. The PUMC PFS primary model omits stage and its extended model uses the binary advanced-stage indicator.

The historical residualised Welch correlation is 0.330, while the harmonised patient regression correlation is 0.363 with 96 and 60 top-500 overlaps. These statistics have different definitions. The source-only snapshot has not been rerun end-to-end from a clean environment. The original data and full historical intermediate pipeline are not distributed here. Independent human verification and data-use review remain outstanding.

This snapshot is a local archive candidate. No Zenodo DOI has been assigned. Do not represent its creation date as a prospective registration.


Revision v44 adds historical phosphoprotein analysis sources and derived summaries. The PUMC substrate analysis (a148) and TCGA RPPA family analysis (a101/a104) are distinct assays. Historical source inputs and dependencies require separate preparation. No clean end-to-end rerun was performed.
