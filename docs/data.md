# DATA

## Data Structure

- **Input pairs**: `(first_fraction_CT, n-th_fraction_CT)` where n ranges from 2 to typically 30.
- **Conditional variable**: First fraction CT scan.
- **Target**: Learn probability distribution of anatomical variants matching real n-th fraction CTs.

## Data Organization

Supply a local dataset in the `dataset` directory at the repository root. This directory is excluded from version control.

### Data format and origin

All data files are stored in **NIfTI format** (`.nii` or `.nii.gz`) and have been converted from original DICOM files:

- **DICOM CT** → NIfTI 3D volumes,
- **RT DOSE** → NIfTI 3D dose maps,
- **RT STRUCT** → NIfTI 3D segmentation masks.

### Fraction CT scans in `dataset/CT`

Contains CT images from multiple radiation therapy fractions for each patient:

- **First fraction CTs**: Used as conditional input for generative models (planning CT).
- **N-th fraction CTs** (n = 2 to ~30): Real anatomical variants serving as ground truth.

### 3D dose maps in `dataset/DOSES`

Contains calculated 3D dose distributions:

- **Planned dose map**: Available only for the first (planning) fraction. Voxel-wise radiation dose values in Gy.

### Segmentation masks in `dataset/STRUCTURES`

Contains 3D segmentation images for:

- **Organs at risk (OARs)**: Critical structures to be spared from radiation.
- **Target volumes**: Tumor and planning target volumes (PTV, GTV, CTV).

## Data Splitting

Use [`create_data_split_dict()`](../src/data_utils.py) to generate patient-level splits.

- **Train/test split**: Per-patient assignment (prevents data leakage). The ratio of train to test is 80/20.
- **Cross-validation**: Train data further split into 5 folds (per-patient).
- **Split assignments**: The helper saves them to `dataset/data_dict.json` by default. Training and evaluation preparation read the saved split file.
