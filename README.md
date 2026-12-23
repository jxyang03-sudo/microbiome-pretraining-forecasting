# Pretraining deep learning models for gut microbiome forecasting in small longitudinal cohorts

This repository contains the code used for the analyses in the manuscript "Pretraining deep learning models for gut
microbiome forecasting in small longitudinal cohorts". It covers data preparation, pretraining, downstream training
and evaluation, the reference forecasts, the statistical analyses, and the scripts that build the tables and figures
from aggregate results.

No data are included. All input data are public and are listed under [Data](#data).

## Software environment

All model fitting ran on CPU nodes of a Slurm cluster with:

- Python 3.11.4
- PyTorch 2.6.0 (CPU build)
- NumPy 1.26.4

See `requirements.txt`. The figure scripts additionally use Matplotlib (version 3.11.2 was used);
`research_reports/manuscript_v1_20261213/figures_v53/recolor_s5_v53.py` uses PyMuPDF (version 2.2 was used). The export of the
curatedMetagenomicData resources (`benchmarks/hmp2_extpretrain_v2/export_tables.R`) runs in R with the
curatedMetagenomicData resources downloaded beforehand.

Commands are run from the repository root, for example `python -B -m submission.unified_abc_v1.submit ...`.
The project directory is given by the placeholder `/path/to/microbiome-pretraining-forecasting`; replace it with the
location of your copy. It occurs in
`benchmarks/hmp2_extpretrain_v2/data_v2.py`, `benchmarks/hmp2_pretrain_v1/data.py`,
`submission/unified_abc_v1_p1mask/submit.py`, `benchmarks/paper1_hall_test_v1/run.py` and the Slurm scripts
(`*.sbatch`, `*.sh`).

## Data

| Data | Source | Used for |
|---|---|---|
| Stool metagenomic profiles (relative abundance, MetaPhlAn 3) | curatedMetagenomicData 3.21.8 | HMP2 forecasting cohort and the HMP2 pretraining corpus (studies other than HMP2 and HallAB_2017) |
| HallAB_2017 stool metagenomic profiles (relative abundance, MetaPhlAn 3) | curatedMetagenomicData 3.21.8 | External validation of the HMP2 models; screening of the HMP2 pretraining corpus for near-duplicate profiles |
| HMP2 sample metadata (`hmp2_metadata_2018-08-20.csv`) | Inflammatory Bowel Disease Multi'omics Database (IBDMDB) | Linking HMP2 profiles to participants and sampling days |
| 16S rRNA amplicon tables of allogeneic hematopoietic cell transplantation recipients | figshare (CC BY 4.0) | MSK forecasting cohort and the MSK pretraining corpus |

File identifiers, download dates and SHA-256 digests are given in the Supplementary Methods of the manuscript; the
digests of the MSK files are also checked in `benchmarks/msk_validation_v1/inputs.py`. The code expects the
downloaded files under `data/` (see the paths at the top of `benchmarks/hmp2_extpretrain_v2/data_v2.py`,
`benchmarks/hmp2_pretrain_v1/data.py` and `load_msk` in `benchmarks/unified_abc_v1_frozen/cohorts.py`).

## Repository layout

| Path | Content |
|---|---|
| `benchmarks/unified_abc_v1_frozen/` | Frozen code of the study design: cohorts and pretraining corpora, feature space and transformation, pretext tasks and pretraining schedules, stopping rule, downstream training and evaluation, statistics, input acceptance and provenance checks. This copy was frozen before the formal runs and was imported as `benchmarks.unified_abc_v1_frozen` (environment variable `U1_PACKAGE`). |
| `benchmarks/hmp2_extpretrain_v2/`, `benchmarks/hmp2_pretrain_v1/`, `benchmarks/msk_validation_v1/`, `benchmarks/msk_mechanism_v1/`, `benchmarks/tpatchgnn_pilot_v1/` and other `benchmarks/` folders | Modules from earlier stages of the project that the frozen code imports: data building for curatedMetagenomicData, HMP2 and MSK, the HyperIMTS and t-PatchGNN implementations, training utilities and helpers. Only the modules that are imported are included. |
| `submission/unified_abc_v1/` | Submission and monitoring of the pretraining tasks on Slurm. |
| `submission/unified_abc_v1_down/`, `submission/unified_abc_v1_down_local/` | Downstream stage (fine-tuning and evaluation). |
| `submission/unified_abc_v1_p1ctx_a/` | Comparison A arms (masked reconstruction with history and with single visits). |
| `submission/unified_abc_v1_p1ctx_own/` | Comparison B arms (forecasting and masked-reconstruction pretraining on the same earlier visits). |
| `submission/unified_abc_v1_p1ctx/`, `submission/unified_abc_v1_p1ctx_grid/` | Pretraining-context sensitivity analysis. |
| `submission/unified_abc_v1_p1mask/`, `submission/unified_abc_v1_p1mask_hist/` | Mask-rate sensitivity analysis. |
| `submission/unified_abc_v1_posthoc*/`, `submission/unified_abc_v1_coverage/`, `submission/unified_abc_v1_detection/` | Analyses of the downstream results (see below). |
| `submission/unified_abc_v1_posthoc3/lme_paired.py`, `submission/unified_abc_v1_posthoc6/ridge.py` | Linear mixed-effects reference, and the pooled ridge regression copied from `linear.py` so that per-patient errors can be paired with the neural network models. |
| `submission/feature_map_v1/`, `submission/corpus_table_v1/`, `submission/corpus_table_v2/` | Mapping of input taxa to model features and the description of the pretraining corpora. |
| `benchmarks/paper1_hall_test_v1/` | External validation of the HMP2 models in HallAB_2017 (see [External validation in HallAB_2017](#external-validation-in-hallab_2017)). |
| `research_reports/unified_design_v1_20261129/` | Simple reference forecasts (`simple_baselines_20261201`: History Mean and Last Observation), the two ridge regression references (`linear_baselines_20261208/linear.py`: per-feature and pooled ridge regression) and scripts that build tables and figures. |
| `research_reports/manuscript_v1_20261213/` | Scripts that build the manuscript tables, figures and additional files from aggregate results. |

Each analysis package has its own unit tests (`test_*.py`), which run on synthetic data. Set
`U1_PACKAGE=unified_abc_v1_frozen` first, because the tests otherwise look for the development copy of the design
code, which is not included:

```
export U1_PACKAGE=unified_abc_v1_frozen
python -B -m unittest <package>.<test_module>
```

With Python 3.11, PyTorch 2.6.0 (CPU) and NumPy 1.26.4, 664 tests run; one test
(`submission.unified_abc_v1_posthoc3.test_posthoc3`, `test_reference_is_the_aggregate`) needs the aggregate output of
the linear references, which is not included, and reports an error.

## Where the results in the manuscript come from

Table and figure numbers refer to the Nature Communications version of the manuscript. Supplementary tables and
figures are those of its Supplementary Information, and Supplementary Data are the separate data files.

| Manuscript item | Code |
|---|---|
| Table 1 | `research_reports/unified_design_v1_20261129/table1_20261210/` |
| Table 2, Supplementary Tables 3 and 4 | `submission/unified_abc_v1_posthoc6b/`, `research_reports/manuscript_v1_20261213/tables_v35/` |
| Table 3, Supplementary Table 11, Fig. 6 | `submission/unified_abc_v1_posthoc13/` (detection classes from `submission/unified_abc_v1_detection/`), `research_reports/unified_design_v1_20261129/table_s_four_20261213/`, `research_reports/manuscript_v1_20261213/figures_v42_data/` |
| Fig. 1 | `research_reports/manuscript_v1_20261213/figures_v42_fig1/` |
| Fig. 2 | values of Supplementary Table 5 |
| Figs. 3 and 4 | `research_reports/unified_design_v1_20261129/figure_data_20261210/` (figure data from the downstream audits), `research_reports/manuscript_v1_20261213/figures_v42_data/` |
| Fig. 5 | `research_reports/manuscript_v1_20261213/figures_v42_data/` (values of Supplementary Table 4) |
| Fig. 7, Supplementary Data 5 | `benchmarks/paper1_hall_test_v1/` (drawing: `research_reports/manuscript_v1_20261213/hallab_release_20261221/figures.py`) |
| Supplementary Figs. 1 and 10, Supplementary Data 1 and 2 | `submission/unified_abc_v1_posthoc7/`, `research_reports/unified_design_v1_20261129/strata_figure_20261211/`, `research_reports/manuscript_v1_20261213/figures_v42_data/` |
| Supplementary Fig. 2 | `research_reports/manuscript_v1_20261213/figures_v35_figS2/` |
| Supplementary Fig. 4 | `research_reports/manuscript_v1_20261213/figures_v19/` |
| Supplementary Fig. 5 | `research_reports/manuscript_v1_20261213/figures_v20_timeline/` |
| Supplementary Figs. 6 and 7 | `research_reports/manuscript_v1_20261213/figures_v29_architecture/` |
| Supplementary Fig. 8 | `research_reports/manuscript_v1_20261213/figures_v36_arms/` |
| Supplementary Table 2 | `submission/unified_abc_v1_posthoc8/`, `research_reports/unified_design_v1_20261129/table_s_main_20261212/` |
| Supplementary Table 5 | `submission/unified_abc_v1_posthoc6/`, `research_reports/unified_design_v1_20261129/table_s3_s7_s10_20261213/` |
| Supplementary Table 6 | `submission/unified_abc_v1_posthoc9/af15.py`, `research_reports/unified_design_v1_20261129/table_s_context_a_20261213/` |
| Supplementary Table 7 | `submission/unified_abc_v1_posthoc9/b_context.py`, `research_reports/unified_design_v1_20261129/table_s_context_b_20261213/` |
| Supplementary Table 8 | `submission/unified_abc_v1_posthoc10/`, `research_reports/unified_design_v1_20261129/table_s10_v2_20261213/` |
| Supplementary Table 9 | `submission/unified_abc_v1_posthoc11/`, `research_reports/unified_design_v1_20261129/table_s_c_20261213/` |
| Supplementary Table 10 (pretraining stopping status and downstream set sizes) | `submission/unified_abc_v1_posthoc12/`, `research_reports/unified_design_v1_20261129/table_s_stop_20261213/` |
| Supplementary Fig. 9 | counts from `research_reports/manuscript_v1_20261213/corpus_counts_20261220/count_corpus.py` (drawing: `research_reports/manuscript_v1_20261213/journal_revision_20261221/art.py`) |
| Supplementary Tables 12 and 13 | `submission/corpus_table_v1/`, `submission/corpus_table_v2/` |
| Supplementary Data 1 to 4 | `research_reports/manuscript_v1_20261213/make_additional_files_v*.py`, `submission/feature_map_v1/` |
| Distances between the pretraining corpora and the cohorts (Methods) | `submission/unified_abc_v1_coverage/` |
| Candidate participants and studies of the HMP2 pretraining corpus, and pretraining participants without an admissible pair in comparison B (Methods) | `research_reports/manuscript_v1_20261213/corpus_counts_20261220/count_corpus.py` (read-only; run from the repository root with `PYTHONPATH=.`) |

The table and figure scripts read aggregate results (JSON files written by the analysis packages) and, for some
figures, the tables of the manuscript files; these inputs are checked by their SHA-256 digests and are not included.

The exploratory architecture screen summarized in Supplementary Table 1 and Supplementary Fig. 3 was run with an
earlier pipeline. Its code is not part of this repository; the scripts that build Supplementary Table 1 and
Supplementary Fig. 3 from its summaries are included
(`research_reports/unified_design_v1_20261129/model_screening_table_20261210/`;
Supplementary Fig. 3 is drawn by `research_reports/manuscript_v1_20261213/journal_revision_20261221/art.py`).

## Figures

The figures of the manuscript are the files written to `figures_v66/` by a chain of scripts under
`research_reports/manuscript_v1_20261213/`. Each script loads or copies the output of the previous one, redraws
some of the panels and writes a new folder; it does not modify earlier folders. The order is:

1. `figures_v51/make_figs_v51.py`, which draws the data figures from the aggregate results with the earlier scripts in
   `figures_v17/` to `figures_v42_fig1/`;
2. `figures_v52/`, `figures_v53/` (including `recolor_s5_v53.py`), `figures_v54/`, `figures_v55/` and `figures_v59/` to
   `figures_v64/`, which revise layout and colors; `figures_v60/` takes the architecture schematics from
   `architecture_v1/` and the cohort flowchart from `flowchart_v1/`;
3. `hallab_release_20261221/figures.py`, which redraws Fig. 1, adds Fig. 7 from the aggregate HallAB_2017 results
   and writes `figures_v65/`. It takes Supplementary Fig. 5 from the compiled manuscript build, where it is the file
   `figures_v53/figS5_sampling_timelines.pdf`;
4. `journal_revision_20261221/art.py`, which redraws Supplementary Figs. 3 and 9 and writes `figures_v66/`.

| Manuscript item | File in `figures_v66/` (PDF and PNG) |
|---|---|
| Fig. 1 | `fig1_design` |
| Fig. 2 | `fig2_learning_curves` |
| Fig. 3 | `fig3_comparison_A_pct` |
| Fig. 4 | `fig4_comparison_B_pct` |
| Fig. 5 | `fig5_linear_references` |
| Fig. 6 | `fig7_detection_status` |
| Fig. 7 | `fig8_hallab` |
| Supplementary Fig. 1 | `figS1_strata_absolute` |
| Supplementary Fig. 2 | `figS2_next_training_size` |
| Supplementary Fig. 3 | `figS3_screening` |
| Supplementary Fig. 4 | `figS4_patient_share` |
| Supplementary Fig. 5 | `figS5_screening` (copy of `figures_v53/figS5_sampling_timelines`) |
| Supplementary Fig. 6 | `figS6_hyperimts` |
| Supplementary Fig. 7 | `figS7_tpatchgnn` |
| Supplementary Fig. 8 | `figS8_arms` |
| Supplementary Fig. 9 | `figS9_cohort_feature_flow` |
| Supplementary Fig. 10 | `fig6_strata_MSK_8` |

## External validation in HallAB_2017

`benchmarks/paper1_hall_test_v1/` applies the saved HMP2 downstream models (all arms of both architectures) to the
HallAB_2017 participants. No neural network model is fitted or updated. The linear references (linear mixed-effects
model and pooled ridge regression) are refitted on HMP2 with the original code, checked against the aggregate results of
the original fits, and their saved parameters are then applied to HallAB_2017.

The validation runs as four separate stages, each started on its own from the repository root:

```
export U1_PACKAGE=unified_abc_v1_frozen
python -B benchmarks/paper1_hall_test_v1/run.py STAGE --authorized-stage STAGE
```

| Stage | Content |
|---|---|
| `dates` | Sampling days and eligibility of the HallAB_2017 participants. |
| `identity` | Overlap screen of HallAB_2017 against the HMP2 cohort and the pretraining fit and validation sets: shared sample identifiers, shared sequencing accessions and profiles with an L1 distance below 0.01. Any match stops the validation. |
| `preflight` | Inventory and digest check of every saved weight file, re-prediction of HMP2 test patients with a sample of the saved weights for comparison with the saved predictions, and the refit of the linear references on HMP2. |
| `score` | Predictions for all HallAB_2017 targets and the paired summary statistics. |

`run.py` must be run by file path, not with `-m`. Each stage writes to `runs/protocol_v2/STAGE/`, refuses to overwrite
an existing directory, and starts only if the receipts (`done.json`) of the earlier stages and the digests of the code
are unchanged. Per-patient predictions are written to `runs/protocol_v2/score/private/`; `summary.json` holds the
aggregate results. The code reads `data/hmp2_extpretrain_v2_20261122/built.npz` (written by
`benchmarks/hmp2_extpretrain_v2/data_v2.py`), the saved downstream runs and two aggregate result files
(`benchmarks/unified_abc_v1_posthoc6b/paired6b.json`, `benchmarks/unified_abc_v1_posthoc8/bh8.json`), which are checked
by their SHA-256 digests and are not included. `run.py` checks that it runs in the project directory; replace the
placeholder path in it as described above.

The `preflight` stage accepts the per-prediction matrices of the original linear fits (`--lme-archive`,
`--ridge-archive`). These matrices had not been saved, so the formal run passed `absent` for both and the linear
references were checked against the aggregate results only. The Slurm scripts in `jobs/` are the ones that ran. They
begin by checking the file digests listed in `SHA256SUMS_v2.txt`, which is not included; remove or adapt that line
before use.

## Provenance

See `PROVENANCE.md` for the origin of the files and the SHA-256 digests of the copies that ran.

## Third-party code

The HyperIMTS and t-PatchGNN implementations are adapted from PyOmniTS (MIT License). See `THIRD_PARTY_NOTICES.md`.

## Version

The version used for the manuscript is tagged `v1.0`.

## Authors

Jiongxuan Yang (jyang5@uab.edu) and Nengjun Yi (nyi@uab.edu)

## License

MIT. See `LICENSE`. Third-party code keeps its original license (see `THIRD_PARTY_NOTICES.md`).
