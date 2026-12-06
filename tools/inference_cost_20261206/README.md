# Actual v3 inference harness — 6 December 2026

This dated module preserves the exact `common.py`, `measure.py` and
`SOURCE_MANIFEST.json` from the package used for the completed seven-condition
profile. The 15 `code_snapshot/` files match both the earlier frozen model
snapshot and the recorded source manifest byte for byte. Third-party licenses
and provenance are retained. `HARNESS_COMPARISON.json` records old/v3 digests.

**No automatic launch:** reading, extracting, copying, or importing these source
files does not run training or GPU measurements. No launcher or ready-to-run
private mapping is included. `measure.py` only enters its command-line driver
under `if __name__ == '__main__'`. Its explicit `run` command performs inference
only; it does not train, install dependencies or download pretrained weights.
This packaging step did not execute it.

The original v3 private configuration, Windows/WSL paths, user names, input
spreadsheet, checkpoint files and copied training configs are intentionally
excluded. The public result/coverage files are **descriptions**, not a substitute
for a runnable local checkpoint mapping. Exact rerunning needs those locally
available assets, a reviewed mapping and a compatible CUDA/Mamba environment.
Consequently this is source transparency for the completed measurements, not a
self-contained reproduction bundle or a request to run more work.

For a separately authorized rerun, the CLI requires explicit `--mapping` and
`--out` paths; `--use-measurement-plan` selects the declared available-weight
plan and `--require-maxvit-initialization pretrained` checks initialization.
The available-weight mode validates the selected models/seeds, skipped ensembles,
checkpoint SHA-256, parameter counts, manifest SHA-256 and diagnostic equivalence.
A newly generated raw report can contain local paths and metadata: sanitize it
before public distribution, as was done for the dated public results.

Compared with the archived harness, v3 adds explicit partial-panel validation,
per-checkpoint primary-identity reporting, parameter/manifest digest checks and
provenance capture. The timed forward/probability averaging definitions are
unchanged between these two source snapshots; the final reported values come
only from the completed v3 report.

See [completed profiles](../../measurements/2026-12-06/README_EN.md).
The older sibling `inference_cost/` and `inference_cost_package.zip` remain an
archive of earlier preparation instructions and checks. This module documents
the sources for the completed measurements.
