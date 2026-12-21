# Provenance of the code in this repository

## Origin of the files

- `benchmarks/unified_abc_v1_frozen/` and `benchmarks/msk_mechanism_v1/` were taken from the copies on the computing
  cluster that the analyses imported. The frozen design code was imported as `benchmarks.unified_abc_v1_frozen`
  (environment variable `U1_PACKAGE`), so these are the files that ran.
- All other files were taken from the working copy of the project. For every Python module that the cluster runs
  imported, the SHA-256 digest of the working copy was compared with the copy on the cluster and was identical.
  A few scripts ran only on the operator's machine: `submission/unified_abc_v1_posthoc12/stop12.py` (sent to the
  cluster through standard input), `submission/unified_abc_v1_down_local/continue_formal.sh`, and the scripts under
  `research_reports/`, which read aggregate results only.
- Only the modules needed by the reported analyses are included, found by following the imports from the analysis
  packages. A few helper modules of analyses that are not reported (`submission/unified_abc_v1_posthoc/`,
  `submission/unified_abc_v1_mae/`, `submission/unified_abc_v1_preview/`) are included because reported analyses
  import functions from them.
- `benchmarks/paper1_hall_test_v1/` (external validation in HallAB_2017) was taken from the working copy; the SHA-256
  digest of every Python module was compared with the copy on the cluster that ran and was identical. Its Slurm
  scripts (`jobs/`) were taken from the cluster.

## Digests

`provenance_sha256.tsv` lists, for every file, the SHA-256 digest of the copy that ran and of the file in this
repository. Where the two digests differ, the files differ only in comments, docstrings and string constants, such as
the placeholders `/path/to/microbiome-pretraining-forecasting` for the project directory and
`user@cluster.example.edu` for the cluster host. For every such Python file, the syntax tree with all string constants
blanked is identical to that of the copy that ran. Shell and Slurm scripts differ only in the placeholders.

## Tests

The unit tests of all included packages were run on the files in this repository and on the copies that ran (Python
3.11, PyTorch 2.6.0 CPU, NumPy 1.26.4). The outcomes were the same apart from file paths in error messages and one
transient Windows file-access error. In this repository all tests use `U1_PACKAGE=unified_abc_v1_frozen`; the 25 tests
of `benchmarks/paper1_hall_test_v1/` were run on the copies that ran with the development copy of the design code
(`U1_PACKAGE=unified_abc_v1`), which is not included. All of them passed in both settings.
