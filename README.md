# PIK3CA cervical cancer analysis

Source snapshot for the v44 manuscript, *Transcriptional and proteomic correlates of PIK3CA E542K/E545K in cervical cancer: discovery in TCGA and external evaluation in PUMC*.

This repository contains analysis and verification scripts, recorded environment information, an inventory of key inputs, and aggregate phosphoprotein summaries. It contains no patient-level input matrices. The earlier [v1.0.1 repository](https://github.com/teamhuang/PIK3CA-cervical-cancer-analysis/releases/tag/v1.0.1) predates the harmonised analyses in this snapshot.

## Scope and limitations

The PC1, rank-overlap and protein analyses were specified retrospectively after inspection of the PUMC entry contrast. The analysis history is documented in [the analysis notes](docs/analysis_notes_v44.md). The source snapshot has not been rerun end to end in a clean environment. The input manifest covers key inputs, and is not a complete dependency lock. Historical intermediates and authorised source data must be prepared separately. The local snapshot check does not establish independent scientific verification.

## Environment

Use Python 3.10 and install `requirements.txt` in an isolated environment. The recorded environment is in `analysis_environment.json`. Historical scripts may need additional dependencies and input preparation as described in their headers.

```bash
python -m venv .venv
# Activate .venv for your operating system
python -m pip install -r requirements.txt
python scripts/check_snapshot.py
```

The check verifies file hashes and Python syntax without running analyses.

## Analysis entry points

Run scripts from a separate project root with the permitted inputs and historical intermediates at their expected paths. Review each script before execution because some historical scripts write outputs into existing directories.

| Script | Purpose |
| --- | --- |
| `run_v38.py` | Panel-excluded PC controls |
| `extra_v38.py` | Rank overlap, protein controls and specification sensitivity |
| `biology_v38.py` | Functional annotation and PUMC survival sensitivity |
| `analysis_v39.py` | Common-loading transfer and patient-level sensitivity analyses |
| `pfi_v39.py` | Exploratory TCGA PFI analysis |
| `verify_headlines_v40.py`, `verify_independent_v41.py` | Numerical checks using source inputs and saved draws |
| `revision_v25/code/rr_a148_phospho_activity.py` | Historical PUMC phosphoproteome substrate sets |
| `analysis/a101_rppa_pi3k_formal.py` | TCGA RPPA antibody-family analysis |

See `input_manifest.json` and individual script headers for required inputs. Source data are subject to the original repositories' access terms. TCGA/GDC and dbGaP controlled data require appropriate authorisation. Do not commit individual-level records, credentials or restricted data.

## Provenance

The snapshot corresponds to the manuscript's Additional file 3. Aggregate outputs included for the historical phosphoprotein analyses are labelled by assay. The original source archive SHA-256 is recorded in `docs/source_archive_sha256.txt`. File integrity hashes are in `script_sha256.json`. 

## Licence

No licence has been selected for this snapshot. Confirm rights and choose an appropriate licence before granting reuse permissions.

## v48 supplementary analyses

The v48 update adds the harmonised PUMC correlation permutation, TCW sensitivity
summary, two-sided CN-CC/Ojesina rank tests and a TCGA 3q segment proxy sensitivity.
Run `rank_permutation_v47.py` and `analyses_v48.py` from a prepared project root.
The latter calls the data assembly in `analysis_v39.py` and requires the local
source matrices, historical intermediates, GDC masked segments and case manifest.
These inputs are not distributed here. Obtain them under their respective terms.
The 3q measure is a length-weighted segment-mean proxy, not a GISTIC call.
Only aggregate outputs are included. The code is shared on GitHub.

## v49 figure presentation

The analysis estimates are unchanged from v48. Run
`python plot_figures_v49.py` to render Figure 3 and Figure S8 from
the bundled aggregate estimates. Figure S8 emphasises the stage- and
genotype-adjusted model while retaining the initial model.
