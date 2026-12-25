# PIPELINE

The pipeline uses each patient's first-fraction CT as the planning CT and generates plausible follow-up anatomies from it. Real follow-up scans provide references for image and structure evaluation. The optional OpenTPS workflow uses generated anatomies as optimization scenarios and recalculates the resulting plans on real CTs.

See [environment setup](setup.md), [dataset layout](data.md), and [model training](training.md). OpenTPS settings and machine inputs are described below.

## CLI and Stage Order

Run commands from the repository root because the default data, weights, configuration, and output paths are relative to the working directory.

If the project's virtual environment is already active, you can omit the `uv run` prefix from the examples.

```sh
uv run python -m src.pipeline.cli --help
uv run python -m src.pipeline.cli <stage> [options]
```

| Stage | Reads | Writes or runs |
| --- | --- | --- |
| `prepare` | Saved patient split and the raw fraction CTs listed for the selected split | Normalized planning and follow-up CT tensors in `processed_ct` |
| `encode` | Prepared planning CTs and the selected VAE checkpoint or PCA atlas | Planning latents in `latents` for `image_flow`, or planning-to-atlas displacement fields in `atlas_dvf` for `pca` |
| `generate` | Planning latents and both image-flow checkpoints, or planning-to-atlas fields from `encode`, prepared planning CTs, and the fitted PCA model | One HU CT tensor per generated variant in `generated_ct`, with an atlas-space displacement field sampled from the PCA model for each PCA variant |
| `evaluate` | Generated CTs, the prepared CT directory, structure label maps (default `dataset/STRUCTURES`) for structure scoring, dose scoring, or OpenTPS, and other inputs required by the enabled workflows | Image similarity, optional structure similarity, pairwise variety, and enabled dose metrics, with OpenTPS run before evaluation when `--generate-robust-doses` is set |
| `dose-generate` | OpenTPS settings, raw and prepared CTs, planning structures, and any generated CTs selected by the settings | Optimized-plan records, recalculated doses, and a manifest in `robust_dose` |
| `dose-evaluate` | A saved OpenTPS manifest and its associated data, or supplied clinical and optional predicted doses | Dose CSVs only, with OpenTPS run first when `--generate-robust-doses` is set |
| `all` | Saved patient split, raw CTs, selected model artifacts, and OpenTPS inputs | `prepare → encode → generate → dose-generate → evaluate`, with dose scoring enabled by default in the final evaluation |

`all` always generates OpenTPS doses. `--no-dose-metrics` disables dose scoring, and `--no-generate-robust-doses` affects only the standalone evaluation stages. Use the following sequence for image and structure evaluation without OpenTPS.

```sh
uv run python -m src.pipeline.cli prepare
uv run python -m src.pipeline.cli encode --model-type image_flow
uv run python -m src.pipeline.cli generate --model-type image_flow --cts-per-patient 5
uv run python -m src.pipeline.cli evaluate --no-dose-metrics
```

### Options and paths

| Option | Default and effect |
| --- | --- |
| `--model-type` | `image_flow`. Use `pca` for both encoding and generation to select the atlas-based model. |
| `--cts-per-patient`, `--steps` | 1 variant and 30 rectified-flow sampling steps. The PCA sampler uses the variant count. |
| `--evaluation-split`, `--validation-fold` | `test`, fold 0. Use `--evaluation-split val` to prepare a validation fold. Keep the split and relevant directory overrides consistent across stages. |
| `--no-validate-paths` | Skips initialization-time path and intermediate-file checks. Settings validation, output directory creation, and checks performed inside the stages still run. |
| `--no-lpips`, `--no-structure-metrics`, `--no-dose-metrics` | Image LPIPS, structure scoring, and dose scoring are enabled by default. Disable the corresponding workflow when running with fewer inputs. |
| `--structure-labels` | `1 2 3 4 5`. Changes the labels evaluated by structure and dose metrics. OpenTPS optimization labels come from its JSON settings. |
| `--generate-robust-doses`, `--no-generate-robust-doses` | Generation is off by default for `evaluate` and `dose-evaluate`. |
| `--no-base-dose-smoke-test`, `--no-dose-structure-warping` | Disables the supplied-dose smoke test or planning-mask warping for supplied-dose scoring. Both are enabled by default. |
| `--scenario-robustness`, `--original-anatomy-comparison` | Opt into additional supplied-dose workflows described below. |
| `--dose-dvh-bin-width` | 1 Gy. Sets the threshold step for cumulative dose-volume histograms (DVHs). |
| `--dose-dx-volume-percents` | `2 5 50 95 98`. Each Dx reports the dose in Gy received by at least x percent of a structure. |
| `--dose-vx-thresholds` | `5 10 20 30 40 50 60 70` Gy. Each Vx reports the percentage of a structure receiving at least x Gy. |

| Configured location | Default path | CLI override | Python `path_overrides` key |
| --- | --- | --- | --- |
| Raw CTs | `dataset/CT` | `--ct-root` | `ct_root` |
| Patient split file | `dataset/data_dict.json` | — | `data_dict_path` |
| Structure label maps | `dataset/STRUCTURES` | `--structures-root` | `structures_root` |
| Clinical doses | `dataset/DOSES` | `--dose-root` | `dose_root` |
| VAE and rectified-flow checkpoints | `src/pipeline/weights/autoencoder.pt` and `src/pipeline/weights/diff_unet.pt` | `--vae-weight-path`, `--rflow-weight-path` | `vae_weight_path`, `rflow_weight_path` |
| PCA artifacts | `src/pipeline/weights/pca` | — | `pca_model_dir` |
| OpenTPS settings | [configs/opentps.json](../configs/opentps.json) | `--opentps-config` | `opentps_config_path` |
| Prepared CTs | `results/testing/processed_ct/<split>` | `--processed-ct-dir` | `processed_ct_dir` |
| Planning latents | `results/testing/latents/<split>` | — | `latent_ct_dir` |
| Planning-to-atlas fields | `results/testing/atlas_dvf/<split>` | `--atlas-dvf-dir` | `atlas_dvf_dir` |
| Generated CTs | `results/testing/generated_ct/<split>` | `--generated-ct-dir` | `generated_ct_dir` |
| Supplied predicted doses | `results/testing/predicted_dose/<split>` | `--predicted-dose-dir` | `predicted_dose_dir` |
| OpenTPS dose outputs | `results/testing/robust_dose/<split>` | `--robust-dose-dir` | `robust_dose_dir` |
| Warped structure masks | `results/testing/warped_structure_masks/<split>` | `--warped-structure-cache-dir` | `warped_structure_cache_dir` |
| Metric CSVs | `results/testing/metrics/<split>` | `--metrics-dir` | `metrics_dir` |

[`TestingConfig`](../src/pipeline/config.py) derives these paths, applies overrides as supplied, validates the selected stage's inputs, and creates the output directories. It defaults to CUDA when PyTorch detects it and otherwise uses CPU. When running the pipeline from Python, pass `device="cpu"` or `device="cuda"` to `TestingConfig()` to select the device explicitly.

## Preparation

[`prepare_test_data()`](../src/pipeline/data/ct_preprocessing.py) loads the saved patient split from `dataset/data_dict.json` by default. It preprocesses the CTs listed in the test split or, with `--evaluation-split val`, the validation subset of the fold selected by `--validation-fold`. Create the split file before running `prepare` or `all` if it is missing. See [Data Splitting](data.md#data-splitting).

Each selected scan is loaded channel-first, reoriented to RAS, clipped to `[-1000, 1500]` HU and scaled to `[0, 1]`. The transform pads and center-crops the image to `512 × 512 × 128` by default, then saves a float32 tensor named after the source, such as `Patient_1_fraction_1_.pt`. Preparation preserves voxel spacing. The configured spacing of `(1.171875, 1.171875, 3.0)` mm is used by inference, registration, and metrics that need physical spacing. The saved CT tensor contains the voxel data without a NIfTI affine.

All selected fractions go into one flat prepared directory. The encoding loader selects filenames containing `fraction_1_`. Image and structure evaluation pair generated variants with later fractions from the same patient.

## Encoding and Generation

[`encode_data()`](../src/pipeline/inference/data_encoding.py) and [`run_generation()`](../src/pipeline/inference/ct_generation.py) select the implementation using `model_type`. Keep that option consistent between the two stages.

### Image flow

1. The MAISI VAE encodes the planning CT in overlapping windows across the first two spatial axes, using the full depth in each window. Halo voxels give the model context at window edges. Encoding keeps the mean of the VAE's latent distribution, so the planning latent is deterministic.
2. Generation scales the planning latent by the configured latent scale (default `1.949401`). Each variant starts from fresh Gaussian noise. At each scheduler step, the rectified-flow U-Net receives the current sample concatenated with the planning latent, plus timestep, spacing, and class conditioning. The scheduler advances the sample using the predicted velocity.
3. The final latent is divided by the latent scale and decoded with the VAE using halo windows. The decoder output is mapped back to HU, clipped to the configured range, rounded, and saved as an integer tensor.

### Atlas-space PCA

1. Encoding loads `atlas.pt` and fits a B-spline deformation per patient with the planning CT fixed and the atlas moving. The resulting dense field maps planning-grid points into atlas space. Each file keeps the prepared planning CT's filename so generation can find its match.
2. Generation loads the PCA mean and explained variances from `meta_and_mean.pt` and the numbered `components/component_*.pt` tensors. For each variant it draws one standard-normal coefficient per component, scales each by the square root of that component's explained variance, and adds the weighted components to the mean field.
3. The sampled atlas field is transported into planning space using the saved planning-to-atlas field. The generator inverts the transported field, uses it to warp the prepared planning CT, and converts the warped CT back to integer HU.

Both generators write `generated_ct/<split>/Patient_<id>/Patient_<id>_gen_<index>.pt`, with variant indices starting at 1. The index identifies a sample for that patient and has no correspondence to a treatment fraction. Generation is stochastic and the CLI exposes no sampling seed option.

## CT Evaluation

[`evaluate_generated_cts()`](../src/pipeline/evaluation/metrics.py) groups generated and reference tensors by patient once and passes those groups to the metric workflows. Scores are written to the metrics directory when there are eligible rows.

| Workflow | Pairing and measurements | CSVs |
| --- | --- | --- |
| Image similarity | Every generated CT against each available follow-up CT for the same patient. The loader converts prepared reference CTs back to HU. Computes MAE, SSIM, PSNR, Sobel edge difference, and optionally slice-averaged LPIPS. | `generated_vs_real_metrics.csv`, `generated_vs_real_summary.csv` |
| Structure similarity | Registers the planning CT to each generated CT with multiscale SimpleITK Demons. Warps planning labels into generated anatomy and compares them with real follow-up labels using Dice and maximum Hausdorff distance. | `generated_vs_real_structure_metrics.csv`, `generated_vs_real_structure_summary.csv` |
| Generated variety | Every unordered pair of generated CTs from the same patient, using image metrics. A patient with one variant has no pairs. | `generated_pairwise_variety_metrics.csv`, `generated_pairwise_variety_metrics_summary.csv` |

Each summary aggregates the rows in its corresponding metrics CSV. Image similarity and generated variety group comparisons by patient. Structure similarity groups comparisons by patient and structure label. Within each group, each comparison contributes equally to the mean for a given metric. The summary reports the mean, sample standard deviation, minimum, maximum, and count of non-missing values for each metric. For example, disabling LPIPS gives it a count of zero in the image summaries. The standard deviation is blank when fewer than two values are available.

Image and structure similarity skip patients with no usable follow-up references. Structure scoring also needs the planning CT and matching structure label maps. An existing, empty reference CT directory is sufficient for variety scoring. Dose scoring can reuse warped masks created earlier in the same evaluation invocation. The files on disk are indexed by a fresh in-memory cache for each invocation.

## Dose Generation and Evaluation

### OpenTPS workflow

[`generate_robust_doses()`](../src/pipeline/planning/robust_doses.py) reads the planning settings and builds patient requests from the prepared CT inventory. Each patient needs one planning CT and at least one prepared follow-up CT, with matching raw NIfTIs. The planning structure map must contain the configured optimization labels. Follow-up CTs without structure maps are skipped during dose recalculation.

Raw CT NIfTIs supply patient geometry and HU data. The generator overlays each selected variant onto the corresponding region of the full planning CT and retains the planning anatomy outside that region. It registers the prepared planning anatomy to the variant, warps the required planning masks within that region, and starts a [separate worker process](../src/pipeline/planning/worker.py) per patient.

#### Planning settings and execution

Sync the project's Python 3.12 environment with `uv sync` before running the workflow. CTs and structure maps must share a patient coordinate frame.

Use [configs/opentps.json](../configs/opentps.json) as the shared setup for comparing generation models. Keep the prescription, beam angles, target and OAR definitions, optimization settings, and scenario sets fixed across comparisons. This setup is intended for dose-based evaluation of generated CTs rather than patient-specific treatment planning.

The configured machine beam model and CT calibration files must exist; relative paths are resolved from the JSON file. Target and OAR labels must match the structure maps. In the repository's prostate dataset, label `4` is the prostate and label `1` is the external body contour. Set `model_name` to identify the method that generated the scenarios, such as PCA or rectified flow; it is recorded in dose manifests and evaluation results.

Once prepared and generated CTs are available, run:

```sh
uv run python -m src.pipeline.cli dose-generate
uv run python -m src.pipeline.cli dose-evaluate
```

Keep `--robust-dose-dir` consistent between the commands if you override it. Evaluating saved doses requires no OpenTPS settings or machine inputs. To run the complete pipeline with five generated variants per patient, use:

```sh
uv run python -m src.pipeline.cli all --cts-per-patient 5
```

This uses the default checkpoints and OpenTPS configuration; override them with `--vae-weight-path`, `--rflow-weight-path`, or `--opentps-config` as needed.

#### Optimization scenario sets

The `scenario_sets` field in [configs/opentps.json](../configs/opentps.json) defines one plan per named set for each patient. The worker always adds the planning CT as scenario 0. OpenTPS uses the same spot weights across all anatomies in a set and minimizes the largest objective penalty across those anatomies.

| Scenario set | JSON value | Anatomies used for optimization | Dose recalculation |
| --- | --- | --- | --- |
| `nominal` (default) | `[]` | Planning CT only. This is the baseline plan for the comparison. | Planning CT and real follow-up CTs with matching structure maps. |
| `all_generated` (default) | `"all"` | Planning CT plus every generated variant available for that patient. With five variants, the optimizer considers six anatomies. | The same real CTs as `nominal`, plus every generated variant in the set. |
| `selected_generated` (example) | `[1, 3]` | Planning CT plus generated variants 1 and 3. The numbers match the `_gen_1.pt` and `_gen_3.pt` filename suffixes. | The same real CTs as `nominal`, plus generated variants 1 and 3. |

Explicit lists must contain unique positive variant indices, and each listed variant must exist for every patient in the run. The value `"all"` requires at least one generated variant per patient. Real follow-up CTs enter at dose recalculation, after optimization. Recalculating each plan on the same real CTs allows the dose report to compare the plans on matching patient anatomies and structures.

#### MCsquare memory use

The default config sets `mcsquare_threads` to `0`, so MCsquare uses all available threads for beamlet and final dose calculations. Set a positive integer to limit the thread count if MCsquare runs out of memory while scoring a CT. Fewer threads can reduce scoring memory and increase run time. Monte Carlo results can vary with the thread count.

During optimization, the worker uses disk-backed sparse beamlet matrices that retain only the voxels used by the objectives. The OS loads matrix pages into RAM as needed. Larger scenario sets can still increase memory pressure during optimization.

On Linux, check the parent error for the worker exit code and the patient's `opentps.log` for the last completed stage. Exit `-9` means the worker received SIGKILL. Check the scheduler or container logs, or search the kernel log to see whether the kill was due to memory.

```sh
journalctl -k -b --grep='Out of memory|Killed process|oom-kill'
```

#### Outputs

The output includes per-patient requests, logs, NIfTI doses, and a settings snapshot. The root `manifest.json` is written after all patients succeed. It records optimization results, recalculated doses and their reference anatomies, the model name from the settings, and hashes of the generated CTs used for planning.

When a manifest exists, [`evaluate_robust_doses()`](../src/pipeline/evaluation/robust_dose_metrics.py) uses the recorded recalculations and real structure maps to compute mean and maximum doses, Dx, Vx, and cumulative DVHs. It writes `opentps_dose_metrics.csv`, `opentps_dose_summary.csv`, `opentps_dose_dvh.csv`, and `opentps_dose_comparison.csv`. The comparison pairs scenario-set results on the same real patient anatomy and structure.

### Supplied-dose workflow

Without a manifest, [`evaluate_predicted_doses()`](../src/pipeline/evaluation/dose_metrics.py) uses the clinical dose root and any files supplied in the predicted dose directory. It skips this workflow if the clinical dose directory contains no dose files. The following workflows use the supplied dose distributions directly.

| Workflow | When it runs | Dose and structures | CSVs |
| --- | --- | --- | --- |
| Base-dose smoke test | Enabled by default. | Applies the fixed clinical fraction-1 dose to original, real follow-up, and generated structure masks. | `base_dose_smoke_test.csv`, `base_dose_smoke_test_summary.csv` |
| Predicted-versus-reference scoring | When predicted doses and the required comparisons are available. | Computes voxel errors and structure-level dose statistics. Matches generated dose files to CTs by scenario stem for structure warping. | `dose_distribution_metrics.csv`, `dose_clinical_metrics.csv`, their summaries, and `dose_dvh.csv` |
| Scenario robustness | With `--scenario-robustness`. | Uses one candidate dose per patient across real and generated anatomy masks, with the clinical fraction-1 dose as a fallback. | `scenario_robustness.csv` and its summary |
| Original-anatomy comparison | With `--original-anatomy-comparison` when predicted doses are available. | Scores the predicted and clinical doses on the fraction-1 structures. | `original_anatomy_comparison.csv` |

## Rerunning Stages and Keeping Results

- Each stage reads its configured input directories. If preparation and encoding succeeded, rerun `generate` directly to sample a different number of CTs. If generated CTs are already available, rerun `evaluate` to change the scoring options. Reuse completed OpenTPS doses with `dose-evaluate` and the same robust-dose directory.
- `prepare` clears the prepared CT directory, `encode` clears its model-specific output directory, and `generate` clears the generated CT directory. `dose-generate` clears its robust-dose directory, including any previous manifest. `evaluate` clears the metrics directory before scoring. A failure after clearing can leave partial outputs. Standalone `dose-evaluate` writes its dose reports without clearing the entire metrics directory.
- Default output paths are scoped only by `test` or `val`. To preserve results across model comparisons or validation folds, use a separate output root in Python, or assign different directories with the applicable CLI overrides. Recalculate doses after changing the generated CTs or planning settings so the manifest and doses describe the same inputs.

### Running stages from Python

The CLI dispatches through [`run_stage()`](../src/pipeline/cli.py). Call it with a `TestingConfig` to run a stage directly. After preparing the environment and configuring the default image-flow checkpoints, start a Python session at the repository root.

```sh
uv run python
```

Run the following example in that session.

```python
from pathlib import Path

from src.pipeline.cli import run_stage
from src.pipeline.config import TestingConfig
from src.pipeline.stages import PipelineStage

stages: tuple[PipelineStage, ...] = ("prepare", "encode", "generate", "evaluate")
for stage in stages:
    config = TestingConfig(
        stage=stage,
        output_root=Path("results/testing/image_flow_example"),
        model_type="image_flow",
        cts_per_patient=5,
        use_dose_metrics=False,
    )
    run_stage(stage, config)
```

This example keeps structure metrics enabled, which requires the structure input directory. Set `use_structure_metrics=False` for image-only evaluation. For PCA, set `model_type="pca"` and supply the trained artifacts at the default location or set `path_overrides={"pca_model_dir": Path("path/to/pca")}`.
