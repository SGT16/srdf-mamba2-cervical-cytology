# Local datasets

## Scope

The benchmark expects user-provided cervical cytology data under one local root.
Dataset files, prepared crops, manifests, and example images are not distributed
in this repository. The study uses cell- and annotated-object-centered crops;
it does not operate on complete slides or patient cases.

Set the root before running any data command:

```bash
export CERVICAL_DATA_ROOT=/absolute/path/to/cervical-data
```

Keep this directory outside the repository or under the ignored local `data/`
directory. Do not commit raw data, derived crops, manifests containing absolute
paths, or sample images.

## Official sources and terms

| Source | Official record | Local target | Terms checked for this release |
|---|---|---|---|
| SIPaKMeD | [Project page](https://www.cs.uoi.gr/~marina/sipakmed.html); publication DOI [10.1109/ICIP.2018.8451588](https://doi.org/10.1109/ICIP.2018.8451588) | `$CERVICAL_DATA_ROOT/sipakmed` | The project page permits public experimental use with citation, but no standard CC/SPDX dataset license was verified. Do not assume unrestricted redistribution. |
| Herlev | [Institutional archive](https://mde-lab.aegean.gr/images/stories/docs/smear2005.zip) | `$CERVICAL_DATA_ROOT/herlev/prepared` | No explicit standard license was verified at the institutional source. A third-party mirror's license does not replace the original provider's terms. |
| CRIC Cervix | Data DOI [10.6084/m9.figshare.12233156.v2](https://doi.org/10.6084/m9.figshare.12233156.v2); publication DOI [10.1038/s41597-021-00933-8](https://doi.org/10.1038/s41597-021-00933-8) | `$CERVICAL_DATA_ROOT/cric_cervix/prepared` | The versioned Figshare record states CC BY 4.0. Preserve attribution, the license notice, and an indication of derivative changes. |
| Large Annotated TCT | Data DOI [10.6084/m9.figshare.27901206.v1](https://doi.org/10.6084/m9.figshare.27901206.v1); publication DOI [10.1038/s41597-025-04374-5](https://doi.org/10.1038/s41597-025-04374-5) | `$CERVICAL_DATA_ROOT/large_annotated_tct/prepared` | The versioned Figshare record states CC BY 4.0. Preserve attribution, the license notice, and an indication of derivative changes. |
| RIVA | Data DOI [10.5281/zenodo.17288879](https://doi.org/10.5281/zenodo.17288879); publication DOI [10.1038/s41597-025-06280-2](https://doi.org/10.1038/s41597-025-06280-2) | `$CERVICAL_DATA_ROOT/riva/cell_binary_prepared` | The Zenodo record states CC BY 4.0. Preserve attribution, the license notice, and an indication of derivative changes. |

Re-check the official record before use because provider pages and terms can
change. This summary is not legal advice and grants no additional data rights.

## Prepared manifest contract

SIPaKMeD is read from its official cropped-cell directory structure. The other
configured sources use a local `manifest.csv` with these fields:

| Column | Meaning |
|---|---|
| `image_path` | Preferably a path relative to the prepared dataset root |
| `label` | Source label used by the protocol's configured class mapping |
| `source_image_id` | Stable source-image or mini-patch identifier used for grouping |

All derivative crops from the same source image or mini-patch must share the
same `source_image_id`. Herlev uses one labelled cell image per group because a
higher-level patient or slide identifier is not available in the prepared
metadata. Group separation therefore prevents known source-crop overlap but
must not be presented as patient-level independence.

The CRIC fine-grained and secondary grouped protocols must reuse the same local
crop catalogue and source-group assignments. Large TCT inputs are annotated
objects and are not exclusively isolated cells. RIVA crops are centered on
target-cell keypoints and can retain neighboring context.

## RIVA preparation

After obtaining and extracting the official archive, the included utility can
prepare the configured local binary crop set:

```bash
python scripts/prepare_riva_cell_binary.py \
  --extracted "$CERVICAL_DATA_ROOT/riva/raw/extracted" \
  --output "$CERVICAL_DATA_ROOT/riva/cell_binary_prepared" \
  --crop-size 224 \
  --cluster-radius 20 \
  --min-annotation-votes 1
```

Review the generated manifest locally. It must not contain host-specific paths
before being shared outside the local environment.

## Augmentation and splitting

Augmentation is sampled online for training only; no augmented files are written
to the dataset directory. The catalogue is grouped and split before transforms
are applied. Validation and test transforms are deterministic. This design
avoids creating duplicate augmented files that could cross partitions.

## Validate local data

Run completeness and group-disjointness checks before training:

```bash
for config in configs/protocols/*.yaml; do
  cervical-check --config "$config"
done

python scripts/audit_dataset_grouping.py
```

The checks must complete without missing files and must report no overlap among
training, validation, and test group sets. Do not use `--allow-incomplete` for a
final run.

The Mendeley LBC collection and the RIVA minimum-two-vote sensitivity variant
are not part of this release's final protocol set.
