# Measured inference costs — 6 December 2026

This folder contains the **seven completed conditions** used in the updated
manuscript cost table: five single-model profiles and the three-model Full and
ImageNet-1K-initialized MaxViT-T ensembles. It is complete for that declared plan,
not the original ten-condition panel. No training or GPU work is started by
opening, extracting or copying this package.

## Results and provenance

- `profiles_full_precision.csv` and `.json`: exact numerical summaries, parameter
  counts, seeds, memory and reporting status. The manuscript rounds these numbers.
- `timing_samples.csv`: all 700 paired CUDA-event and synchronized-host timing
  samples. The 100 repeats per condition are timing repeats, not 100 independent
  model trainings or hardware sessions.
- `condition_coverage.json`: the completed plan and three unmeasured ensembles.
- `protocol_and_limits.json`: input selection, transforms, hardware/software,
  timing boundaries, memory definitions and interpretation limits.
- `checkpoint_provenance_sanitized.json`: checkpoint and metadata digests without
  private paths. No weights, images or individual predictions are supplied.
- `cost_comparisons.csv`: descriptive percentage changes; a positive reduction
  means lower cost than the comparator. These are not statistical tests.

The primary time is **CUDA-event milliseconds**. Memory is **absolute peak
PyTorch tensor allocation in MiB**, not total GPU utilization. Every condition
uses a fresh worker, 30 warmup iterations, 100 timed iterations, 224×224 RGB,
batch 1 and BF16 forward computation on an RTX A5500. Softmax and averaging are
float32. Three ensemble models are resident together and execute sequentially.

All models use the same eight real Herlev images, selected as the first unique
paths after sorting the Full seed-42 fold-0 manifest. **All eight are carcinoma
in situ.** This is a fixed-input cost probe, not representative clinical sampling
or an accuracy evaluation. I/O, preprocessing, host-to-device transfer, model
loading and diagnostic CPU copies are outside the timing interval. Diagnostics
on/off produced identical logits for all tested loaded checkpoints and inputs.

## Scope of the evidence

Full, PlainMamba-L1, matched PlainMamba and pretrained MaxViT-T cost probes have
verified primary-checkpoint identities. Lite uses a retained **trained**
checkpoint, but identity with the primary OOF checkpoint is not established.
Matching architecture and summary classifications do not prove byte identity;
the available evidence also does not prove a different training run. Report Lite
time/memory as implementation cost, without forming a same-checkpoint accuracy–
cost pair with the primary OOF score.

Lite, PlainMamba-L1 and matched PlainMamba ensembles remain **unmeasured** because
all three required seed weights were not available together. Do not estimate
these results by tripling single-model measurements. Hardware/session, input,
precision and batch size are fixed; timing repeats do not measure training-seed
uncertainty. Speed differences compare complete implementations and cannot be
assigned to Mamba-2 kernels, sharing or fusion alone.

These seven profiles replace the earlier standalone inference profiles in the
main cost table. Historical thirteen-model costs in Supplementary Table S6,
and the separate B6 evidence, remain under their own protocols. Do not combine
old training-run peak memory with this inference-only peak memory, or combine
old/new latencies into one controlled ranking.

## Code and publication status

The actual v3 `common.py` and `measure.py` and the verified frozen model snapshot
are at repository-root `tools/inference_cost_20261206/`
([source module](../../tools/inference_cost_20261206/)). The earlier
`tools/inference_cost/` and its ZIP are archived preparation instructions;
they are not the harness version that generated these seven completed profiles.

Exact rerunning requires the private checkpoint mapping, retained weights and
original inputs;
those are intentionally absent, so this is not a self-contained one-command
reproduction bundle. The raw private report is represented by its SHA-256 digest
in the protocol, and local identifiers have been removed from the public data.
