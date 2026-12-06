# SRDF-Mamba reproducibility addendum

This reproducibility addendum is supplied with the study and complements the repository's main README. The public repository's baseline was inspected read-only at commit `d1db85a14a0eff8dcf2dcf2970712bb681045b41`; the snapshot findings below refer to that commit. Publication name: **SRDF-Mamba**; archived executable identifiers retain `srdf_mamba2_*` so that existing records remain traceable. The implemented mixer is Mamba-2.

## Public repository and study release

The [inspected commit](https://github.com/SGT16/srdf-mamba2-cervical-cytology/tree/d1db85a14a0eff8dcf2dcf2970712bb681045b41) has 62 tracked files. Its README, reproducibility guide, profiles and four core source files were checked against the Git blob digests. Training engine, data handling and metric code are byte-identical to the corresponding frozen-base files supplied with the study release.

That public snapshot still lists six protocols including Large Annotated TCT and defines B1–B5 controls. Its model registry lacks B6, and it does not track the backbone-matched PlainMamba or follow-up source scripts included in the study release. Its profiles therefore should not be described as a complete executable specification of the current five-protocol manuscript. The public `models.py` and the supplied base differ in the B6 registry/factory additions and external-source error messages; the Full/Lite computation bodies are unchanged in that file comparison. `public_repository_snapshot.json` records the inspected commit, verified files and scope gaps.

The commands below operate on the **separately supplied study release**, which contains the numerical prediction inputs and additional control sources. This addendum records the baseline repository snapshot separately from those study-release inputs.

## What can be reproduced

| Scope | Available evidence | Boundary |
|---|---|---|
| Evaluation of stored predictions | Five protocol NPZs, four additional-control NPZs, split/group/class keys and analysis scripts in the supplied study release | Recomputes scores and conditional confidence intervals; does not execute the fitted networks |
| Aggregate paired results | `data/matched_comparisons_four_family_full_precision.csv` (4 contrasts), `data/all_current_paired_comparisons.csv` (159 contrasts), and `data/all_current_paired_seed_differences.csv` (477 seed differences) | Aggregate numeric results; no cell images, sample identifiers or sample-level probability arrays |
| Training registry | `experiment_registry.csv` contains 1,965 run records: 1,875 primary fits and 90 repeat fits | The separate 195-run RIVA patch-group analysis is listed separately in `experiment_blocks.csv` |
| Source files for the matched/control analysis | All 66 files in its release manifest and 32 files in the frozen base manifest match their recorded SHA-256 digests in the local study release | A source-file match does not itself prove every historical fit used that source |
| Fitted networks | No checkpoint files occur in the inspected local study package; the 60-control verification also records zero weights | A recorded checkpoint digest is not a downloadable or load-verified checkpoint |

The source scope is detailed in `source_coverage.json`. The earlier project audit reported exact packaged-core matches for **855 of 1,635 base fits**, with source snapshots for **780** not found. That per-run hash ledger is not present in the reduced package available here, so this addendum **does not independently reverify or expand that count**. The additional **330** records consist of 210 factorial/reference fits, 60 standalone/pretraining fits and 60 matched/control-repeat fits. Their presence and seed/epoch metadata are verified by the registry. The study's validation-epoch check was reported for those 330 fits; the machine-readable verification supplied for the last 60 explicitly confirms selection of the earliest maximum validation macro-F1. No new all-330 source-hash or raw-history audit is claimed.

The 32 frozen-base entries are a subset of the 66-file release, so the two manifests yield 98 digest checks of 66 distinct source files. The base manifest's training engine, data, metrics and profiling hashes agree with the corresponding entries in the 66-file manifest. This statement is about the source files supplied here; it does not reconstruct the unavailable 780 source snapshots.

## Directory layout and CPU commands

From the repository root, use the `reproducibility_addendum/` folder. Extract the supplied study release to a separate local directory. Its `analysis/` directory must contain `data/`, `tables/` and `followup60_dec3/`. Replace `/path/to/study-release` below with that directory. The commands have explicit outputs and do not start training.

The addendum's file inventory can be verified with Python's standard library before installing analysis dependencies:

```bash
python3 reproducibility_addendum/make_manifest.py --root reproducibility_addendum --verify reproducibility_addendum/PACKAGE_MANIFEST.json --output outputs/addendum_manifest_verified.json
```

```bash
python3 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r reproducibility_addendum/requirements-analysis.txt

python reproducibility_addendum/make_manifest.py --root /path/to/study-release --output outputs/study_manifest.json --checkpoint-inventory outputs/checkpoints.csv

OPENBLAS_NUM_THREADS=1 python reproducibility_addendum/recompute_matched_four_family.py --analysis-root /path/to/study-release/analysis --output-dir outputs/matched_comparisons

OPENBLAS_NUM_THREADS=1 python /path/to/study-release/analysis/paired_source_group_audit.py --analysis /path/to/study-release/analysis --output outputs/base_comparisons
```

The first comparison command reproduces Full/Lite versus backbone-matched PlainMamba on Herlev and SIPaKMeD. The four-comparison family uses 50,000 source-group bootstrap draws and 98.75% individual intervals. It supersedes the Full-only two-comparison family's 97.5% intervals in the current manuscript. The second comparison command regenerates the separate base comparison families; it does not include the four newly expanded matched comparisons. `analysis/recompute_paired_seed_differences.py` belongs to the archived 155-comparison set and has a fixed 465-row assertion; it should not be run on a 159-comparison replacement table without a deliberate update.

The four-comparison script was run with Python 3.12.16 and the versions in `requirements-analysis.txt`; its numeric results matched the prepared full-precision table. Fresh environment installation and a new GPU training environment were not exercised here. The study's recorded training requirements remain in `analysis/followup60_dec3/source/proje/base/requirements.txt`; this addendum does not silently replace them.

`analysis/generate_figures.py` regenerates scientific figures from the supplied CSV/NPZ data and writes to that analysis directory. Run it only on a working copy if the curated release figures should be preserved. The command does not rebuild the manually prepared architecture diagram.

## Interpretation and inference measurements

Source-group intervals hold trained weights, splits, training seeds and the probability-averaging rule fixed. They do not estimate new-training or new-patient uncertainty. A confidence interval crossing zero is not an equivalence or noninferiority result. The matched comparison exchanges a complete block; it is not a causal decomposition of the total gain.

For a future unified GPU benchmark, use verified trained checkpoints when available and record the model/protocol/seed/fold, class order and file digest. Use identical input shape, batch size, precision, evaluation mode, warm-up, synchronization, timing repeats and output processing. Move diagnostic CPU transfers outside the timed model path and report that decision. Record allocated-memory baseline, absolute peak and baseline-subtracted peak with the same definition for every model. Report single-model and probability-averaged three-model measurements separately. Do not combine whole-training peak memory or across-fit latency SD with a dedicated inference measurement. This addendum contains no new GPU timings and starts no training.

## Sharing boundary

This addendum includes documentation, source-verification metadata, an experiment registry, aggregate comparison CSVs and CPU utilities. It includes no cell images, patient records, absolute personal file paths, model weights or sample-level prediction arrays. The study release is a separate input. The user's local result directories outside that release were not inspected. Source licenses and upstream notices must be retained when source code is copied; this addendum supplies no new repository license or license grant.
