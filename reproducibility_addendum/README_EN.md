# SRDF-Mamba: reproducibility addendum

This folder is the reproducibility addendum supplied with the study. It complements the repository's main README. The repository's baseline was checked read-only at commit `d1db85a14a0eff8dcf2dcf2970712bb681045b41`; the repository-scope findings refer to that fixed 62-file snapshot.

To include the addendum in the repository, place the complete `reproducibility_addendum/` folder at the repository root. Its files remain inside that folder and preserve the root README. Re-running the numerical analyses also requires the study release's separate `analysis/` inputs.

- Start with **REPRODUCIBILITY.md** for exact scope, installation and CPU reproduction commands.
- **experiment_registry.csv** lists 1,965 run records without personal paths or image identifiers. **experiment_blocks.csv** keeps the 195 separate RIVA patch-group fits outside that total.
- **data/** contains the four matched-control contrasts, 159 current paired comparisons and their 477 training-seed differences as CSV files. These are aggregate results, without cell images or sample-level probabilities.
- **source_coverage.json** distinguishes source digests verified in the supplied package from earlier reported coverage that cannot be re-audited from the reduced package.
- **source_manifest_verification.csv** records the 66-file release and 32-file frozen-base digest checks.
- **public_repository_snapshot.json** records the inspected public commit and its current scope gaps: Large Annotated TCT remains in the profiles; B6 and matched-control follow-up sources are not in that snapshot.
- **make_manifest.py** creates a sorted SHA-256 inventory of a chosen local directory or ZIP, optionally with a checkpoint inventory. It reads sequentially and does not extract, upload or execute files.
- **recompute_matched_four_family.py** reproduces the four Full/Lite–matched-PlainMamba contrasts from the separately supplied analysis inputs. It needs CPU only.
- **checkpoint_inventory.csv** has no data rows because no checkpoint files were found in the inspected study package. The inspected baseline public tree also tracks no checkpoint files. The user's local result directories outside the supplied study release were not inspected.

The model is called SRDF-Mamba; executable artifact identifiers keep their existing `srdf_mamba2_*` names. The utility scripts do not start training or GPU profiling, and they do not upload files. No repository license is introduced by this addendum.
