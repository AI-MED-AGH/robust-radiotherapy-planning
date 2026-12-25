# DATA

The dataset follows the same patients across multiple radiotherapy sessions
(fractions). The project uses fraction 1 as the planning CT. Each later CT
records the patient's anatomy at another session. For example, a patient with
three scans contributes two training pairs, (1, 2) and (1, 3). The model learns
the distribution of anatomical changes conditioned on the planning CT.
The number of scans varies by patient.

## Source and Conversion

The dataset comes from a hospital and is confidential. University officials
provided the student research team with converted NIfTI files (`.nii.gz`).
The students did not have permission to view the original DICOM files.
The dataset is excluded from version control. If you have authorized access,
place the supplied files under `dataset/` at the repository root.

The DICOM-to-NIfTI conversion took place before the team received the data.
The conversion tool, script and settings have yet to be disclosed. The table
below explains how the original DICOM objects correspond to the pipeline
inputs. The team has yet to verify the exact conversion steps.

Each `.nii.gz`
file is a gzip-compressed NIfTI image containing one 3D volume and a header
that describes its spatial geometry. Fractions are separate files.

| Original DICOM data | Expected NIfTI representation |
| --- | --- |
| CT image series | One 3D volume per fraction, with slices in physical order and intensities in Hounsfield units (HU). |
| Radiotherapy structure set (RTSTRUCT) | Contours represented as voxels in a single integer label map on the corresponding CT grid, with a consistent ID for each structure. |
| Radiotherapy dose (RTDOSE) | One 3D grid of planned dose values in gray (Gy) for fraction 1. |

Preserve the patient coordinate frame across volumes. Check that the structure
contours overlay the correct anatomy in a viewer that uses the NIfTI geometry.
Matching array dimensions alone cannot establish alignment. In this dataset,
label `1` denotes the external body contour and `4` the prostate. Check the
target and organ-at-risk IDs in [the planning configuration](../configs/opentps.json)
before using another label convention.

## Directory Layout

This example shows a planning scan and one follow-up for patient 7.

```text
dataset/
├── CT/
│   └── Patient_7/
│       ├── Patient_7_fraction_1_.nii.gz
│       └── Patient_7_fraction_2_.nii.gz
├── STRUCTURES/
│   └── Patient_7/
│       ├── Patient_7_fraction_1_.nii.gz
│       └── Patient_7_fraction_2_.nii.gz
└── DOSES/
    └── Patient_7/
        └── Patient_7_fraction_1_.nii.gz
```

Use `Patient_<id>/Patient_<id>_fraction_<n>_.nii.gz` in each directory.
Keep the trailing underscore before the extension. The split helper discovers
only `*.nii.gz` files directly inside each CT patient folder. A plain `.nii`
file will be missed. The directory identifies the modality, so keep the same
filename for the CT, label map and dose belonging to a given fraction.

CT pairing requires only the CT files. [OpenTPS planning](pipeline.md#opentps-workflow)
requires the planning label map and skips follow-ups without a matching map.
The clinical dose under `DOSES/` represents the original plan. Recalculated
scenario doses are separate pipeline outputs.

[CT preprocessing](../src/pipeline/data/ct_preprocessing.py) clips and scales
HU values to `[0, 1]`, pads or crops to the configured size and saves PyTorch
tensors (`.pt`). Keep the original NIfTI files for workflows that need HU
values and spatial geometry.

## Data Splitting

Use [`create_data_split_dict()`](../src/data_utils.py) to generate patient-level splits.

- **Train/test split**: Per-patient assignment (prevents data leakage). The ratio of train to test is 80/20.
- **Cross-validation**: Train data further split into 5 folds (per-patient).
- **Split assignments**: The helper saves them to `dataset/data_dict.json` by default. Training and evaluation preparation read the saved split file.
