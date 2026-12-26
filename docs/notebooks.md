# NOTEBOOKS

The [notebooks](../notebooks) directory contains exploratory experiments, data checks, and manual tests used while developing the CT generation workflow. They document preprocessing decisions, prototype generative models, and inspect pipeline results. They are independent investigations rather than a sequence that must be run in full.

## Running the Notebooks

Select the project Python environment from [setup.md](setup.md) as your notebook kernel. Check paths, settings, and required inputs before running cells; CT experiments use the private dataset described in [data.md](data.md).

Some notebooks use older imports or data formats and may need adaptation. Cells can write data and results. See [pipeline.md](pipeline.md) and [training.md](training.md) for the maintained workflows.

## Notebook Overview

| Notebook | Purpose | Main inputs and results |
| --- | --- | --- |
| [data_range_verification.ipynb](../notebooks/data_range_verification.ipynb) | Inspect CT intensity ranges to inform HU clipping and normalization and identify unusual scans. | Reads training and validation CTs; summarizes minimum/maximum values and displays suspicious scans. |
| [lfm_model_finalization.ipynb](../notebooks/lfm_model_finalization.ipynb) | Compare latent flow model checkpoints and inference step counts, and investigate whether low-HU air values should be forced to a uniform value. | Uses validation CTs and trained checkpoints; saves generated CTs and metrics for comparison and plots representative slices. |
| [maisi_ct_generation.ipynb](../notebooks/maisi_ct_generation.ipynb) | Explore CT generation with the pretrained NVIDIA MAISI VAE and rectified-flow model, including sliding-window encoding/decoding and adding zero-initialized planning-CT conditioning channels. | Requires CTs and downloaded NVIDIA weights; saves prepared CT tensors, latents, adapted weights, and generated CT variants. The added conditioning channels initially have no learned effect. |
| [mnist_flow_matching.ipynb](../notebooks/mnist_flow_matching.ipynb) | Prototype conditional latent flow matching on pairs of MNIST digits from the same class before adapting the approach to CTs. | Downloads MNIST, tunes and trains a VAE and flow model with Optuna, and visualizes reconstructions and generated digit variants at different step counts. |
| [organ_placement_verification.ipynb](../notebooks/organ_placement_verification.ipynb) | Check whether cropping CTs to the central 128 slices preserves the organs represented by structure labels 2–5. | Reads structure masks and summarizes their maximum distance from the scan center. |
| [pipeline_testing.ipynb](../notebooks/pipeline_testing.ipynb) | Manually exercise CT preparation, encoding, generation, and evaluation through the modular pipeline. Includes a separate section for dose-only evaluation. | Uses pipeline configuration, CTs, and checkpoints; produces pipeline outputs and metrics. The dose-only section uses existing CT outputs, structures, and doses. |
| [registration_testing.ipynb](../notebooks/registration_testing.ipynb) | Test multiscale diffeomorphic Demons registration on moving/fixed CT pairs. | Reads a paired-image split dictionary; saves displacement fields, warped images, and a record of completed pairs for resuming the experiment. |
| [scale_factor_computation.ipynb](../notebooks/scale_factor_computation.ipynb) | Estimate the latent scaling factor needed for unit variance in rectified-flow training. | Reads saved training and validation latent tensors; prints global mean, standard deviation, and reciprocal-standard-deviation scale factors for each split and their combination. |
| [train_test_split_testing.ipynb](../notebooks/train_test_split_testing.ipynb) | Explore patient-level train/test splitting, cross-validation folds, and pairing the first fraction with subsequent fractions; also exercise `create_data_split_dict`. | Reads patient CT paths and writes `dataset/data_dict.json`. The manual prototype and utility call use different split representations. |
| [transformations_testing.ipynb](../notebooks/transformations_testing.ipynb) | Explore applying predicted displacement fields to planning CTs and structure masks. | Requires paired-image split records, CTs, masks, and predicted fields; resizes and inverts fields and saves warped CT and structure variants alongside reference masks. |
| [transformations_utilities_testing.ipynb](../notebooks/transformations_utilities_testing.ipynb) | Exercise earlier utilities for preparing moving images, building structure probability maps, and evaluating those maps. | References the former `src.ddf` utilities and deformation outputs. The notebook notes that probability-map creation and evaluation could not be tested because the required data was missing. |
