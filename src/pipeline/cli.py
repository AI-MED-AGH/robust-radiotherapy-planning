"""Command-line entry point for the test pipeline."""

import argparse
from pathlib import Path

from src.pipeline.config import TestingConfig
from src.pipeline.data.ct_preprocessing import prepare_test_data
from src.pipeline.evaluation.metrics import evaluate_doses, evaluate_generated_cts
from src.pipeline.inference.ct_generation import run_generation
from src.pipeline.inference.data_encoding import encode_data
from src.pipeline.planning.robust_doses import generate_robust_doses
from src.pipeline.stages import PIPELINE_STAGES, PipelineStage


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for the testing pipeline.

    The CLI supports running individual pipeline stages or the complete
    pipeline.

    Available stages:
    - prepare: preprocess test CTs
    - encode: encode processed planning CTs into latent space
    - generate: generate CT variants from latent conditions
    - evaluate: calculate evaluation metrics
    - dose-generate: optimize OpenTPS plans and calculate scenario/real-CT doses
    - dose-evaluate: calculate dose metrics
    - all: prepare, encode, generate CTs, generate doses, then evaluate CTs and doses

    Returns
    -------
    args : argparse.Namespace
        Parsed command-line arguments containing:
        - stage
        - model_type
        - device
        - cts_per_patient
        - steps
        - evaluation_split
        - validation_fold
        - no_validate_paths
        - no_lpips
        - no_dose_metrics
        - no_dose_structure_warping
        - scenario_robustness
        - original_anatomy_comparison
        - no_base_dose_smoke_test
        - dose_dvh_bin_width
        - dose_dx_volume_percents
        - dose_vx_thresholds
        - generated_ct_dir
        - atlas_dvf_dir
        - predicted_dose_dir
        - warped_structure_cache_dir
        - dose_root
        - processed_ct_dir
        - metrics_dir

    """
    parser = argparse.ArgumentParser(description="Run CT generation testing pipeline.")

    parser.add_argument(
        "stage",
        choices=PIPELINE_STAGES,
        help=f"Pipeline stage to run: {', '.join(PIPELINE_STAGES)}",
    )

    parser.add_argument(
        "--model-type",
        type=str,
        default="image_flow",
        help="Generative model mode used during encoding and generation",
    )

    parser.add_argument(
        "--cts-per-patient",
        type=int,
        default=1,
        help="Number of generated CT variants per patient",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=30,
        help="Number of rectified flow sampling steps",
    )

    parser.add_argument(
        "--evaluation-split",
        choices=["test", "val"],
        default="test",
        help="Dataset split to run the pipeline on",
    )

    parser.add_argument(
        "--validation-fold",
        type=int,
        default=0,
        help="Cross-validation fold to use when --evaluation-split=val",
    )

    parser.add_argument(
        "--no-validate-paths",
        action="store_true",
        help="Disable path validation during config initialization",
    )

    parser.add_argument(
        "--no-lpips",
        action="store_true",
        help="Disable LPIPS metric calculation during evaluation",
    )

    parser.add_argument(
        "--no-structure-metrics",
        action="store_true",
        help="Disable structure metric calculation during evaluation",
    )

    parser.add_argument(
        "--no-dose-metrics",
        action="store_true",
        help="Disable predicted-vs-reference dose metric calculation during evaluation",
    )

    parser.add_argument(
        "--no-dose-structure-warping",
        action="store_true",
        help="Disable DVF-based planning structure warping for generated-dose structure metrics",
    )

    parser.add_argument(
        "--scenario-robustness",
        action="store_true",
        help="Enable evaluation of candidate doses across generated-anatomy scenarios",
    )

    parser.add_argument(
        "--original-anatomy-comparison",
        action="store_true",
        help="Enable robust-vs-clinical dose comparison on fraction-1 structures",
    )

    parser.add_argument(
        "--no-base-dose-smoke-test",
        action="store_true",
        help="Disable the fraction-1 base-dose smoke test",
    )

    parser.add_argument(
        "--structure-labels",
        type=int,
        nargs="+",
        default=None,
        help="Structure labels to evaluate. Defaults to 1 2 3 4 5",
    )

    parser.add_argument(
        "--generated-ct-dir",
        type=Path,
        default=None,
        help="Optional override for generated CT directory",
    )

    parser.add_argument(
        "--atlas-dvf-dir",
        type=Path,
        default=None,
        help="Optional override for atlas DVF directory",
    )

    parser.add_argument(
        "--predicted-dose-dir",
        type=Path,
        default=None,
        help="Optional override for predicted dose directory",
    )

    parser.add_argument(
        "--dose-root",
        type=Path,
        default=None,
        help="Optional override for reference/ground-truth dose root",
    )

    parser.add_argument(
        "--dose-dvh-bin-width",
        type=float,
        default=None,
        help="Dose bin width in Gy for cumulative DVH output",
    )

    parser.add_argument(
        "--dose-dx-volume-percents",
        type=float,
        nargs="+",
        default=None,
        help="Volume percentages for Dx metrics, for example 2 50 95 98",
    )

    parser.add_argument(
        "--dose-vx-thresholds",
        type=float,
        nargs="+",
        default=None,
        help="Dose thresholds in Gy for Vx metrics, for example 5 10 20 30",
    )

    parser.add_argument(
        "--processed-ct-dir",
        type=Path,
        default=None,
        help="Optional override for processed/original CT directory",
    )

    parser.add_argument(
        "--warped-structure-cache-dir",
        type=Path,
        default=None,
        help="Directory for mask files reused only within the current run",
    )

    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=None,
        help="Optional override for metrics output directory",
    )

    parser.add_argument(
        "--structures-root",
        type=Path,
        default=None,
        help="Optional override for original structure label-map directory",
    )

    parser.add_argument(
        "--generate-robust-doses",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Generate OpenTPS doses before evaluation (default: disabled; all always generates doses)",
    )
    parser.add_argument(
        "--opentps-config",
        dest="opentps_config_path",
        type=Path,
        default=None,
        help="Machine/prescription/scenario settings used when robust dose generation is requested",
    )
    parser.add_argument(
        "--robust-dose-dir",
        type=Path,
        default=None,
        help="Override OpenTPS plans, recalculated doses and manifest directory",
    )
    parser.add_argument("--ct-root", type=Path, default=None, help="Raw CT NIfTI root for dose calculation")
    parser.add_argument("--rflow-weight-path", type=Path, default=None, help="Selected generation model checkpoint")
    parser.add_argument("--vae-weight-path", type=Path, default=None, help="Selected VAE checkpoint")

    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TestingConfig:
    """
    Build a testing configuration from parsed CLI arguments.

    This function converts command-line arguments into a `TestingConfig`
    object. Runtime options are passed directly to the constructor. Optional
    path flags are collected in `path_overrides` and applied during config
    initialization, before input validation and output directory creation.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments returned by `parse_args()`.

    Returns
    -------
    config : TestingConfig
        Configuration object used by the testing pipeline.

    Raises
    ------
    AttributeError
        If required CLI arguments are missing from `args`.

    FileNotFoundError
        If inputs required by the selected stage are missing.

    ValueError
        If configuration settings or required intermediate inputs are invalid.

    """
    config_kwargs = {
        "stage": args.stage,
        "model_type": args.model_type,
        "validate_paths": not args.no_validate_paths,
        "cts_per_patient": args.cts_per_patient,
        "steps": args.steps,
        "evaluation_split": args.evaluation_split,
        "validation_fold": args.validation_fold,
        "use_lpips": not args.no_lpips,
        "use_structure_metrics": not args.no_structure_metrics,
        "use_dose_metrics": not args.no_dose_metrics,
        "use_dose_structure_warping": not args.no_dose_structure_warping,
        "use_base_dose_smoke_test": not args.no_base_dose_smoke_test,
        "use_scenario_robustness": args.scenario_robustness,
        "use_original_anatomy_comparison": args.original_anatomy_comparison,
        "generate_robust_doses": args.generate_robust_doses,
    }

    if args.structure_labels is not None:
        config_kwargs["structure_labels"] = args.structure_labels

    if args.dose_dvh_bin_width is not None:
        config_kwargs["dose_dvh_bin_width"] = args.dose_dvh_bin_width

    if args.dose_dx_volume_percents is not None:
        config_kwargs["dose_dx_volume_percents"] = args.dose_dx_volume_percents

    if args.dose_vx_thresholds is not None:
        config_kwargs["dose_vx_thresholds"] = args.dose_vx_thresholds

    path_overrides = {}
    for attribute in (
        "opentps_config_path",
        "generated_ct_dir",
        "atlas_dvf_dir",
        "predicted_dose_dir",
        "warped_structure_cache_dir",
        "dose_root",
        "processed_ct_dir",
        "metrics_dir",
        "structures_root",
        "ct_root",
        "robust_dose_dir",
        "rflow_weight_path",
        "vae_weight_path",
    ):
        path = getattr(args, attribute)
        if path is not None:
            path_overrides[attribute] = path

    config = TestingConfig(path_overrides=path_overrides, **config_kwargs)

    return config


def run_stage(
    stage: PipelineStage,
    config: TestingConfig,
) -> None:
    """
    Run one selected testing pipeline stage.

    Preparation and inference replace their own outputs. Evaluation stages
    stage CSV files before publishing them, preserving previous results if
    metric calculation fails.

    Supported stages:
    - prepare: preprocess test CTs
    - encode: encode processed planning CTs into latent space
    - generate: generate CT variants from latent conditions
    - evaluate: calculate generated-vs-real and variety metrics
    - dose-evaluate: calculate dose metrics
    - dose-generate: generate OpenTPS plans and scenario/real-CT doses
    - all: prepare, encode, generate CTs, generate doses, then evaluate CTs and doses
      (dose scoring is enabled by default; generation always runs regardless of --generate-robust-doses)

    Parameters
    ----------
    stage : PipelineStage
        Pipeline stage to run.

    config : TestingConfig
        Pipeline configuration object.

    Raises
    ------
    ValueError
        If `stage` is not supported.

    """
    match stage:
        case "prepare":
            prepare_test_data(config)

        case "encode":
            encode_data(config)

        case "generate":
            run_generation(config)

        case "evaluate":
            if config.generate_robust_doses:
                config.validate_intermediate_inputs("evaluate")
                generate_robust_doses(config)
            evaluate_generated_cts(config)

        case "dose-evaluate":
            if config.generate_robust_doses:
                generate_robust_doses(config)
            evaluate_doses(config)

        case "dose-generate":
            generate_robust_doses(config)

        case "all":
            prepare_test_data(config)
            encode_data(config)
            run_generation(config)
            generate_robust_doses(config)
            evaluate_generated_cts(config)

        case _:
            raise ValueError(f"Unsupported stage: {stage}")


def main() -> None:
    """
    Run the testing pipeline CLI.

    This function:
    - parses command-line arguments
    - builds the pipeline configuration
    - runs the selected pipeline stage

    It is used as the entry point when calling:

        python -m src.pipeline.cli <stage>
    """
    args = parse_args()
    config = build_config(args)

    run_stage(
        stage=args.stage,
        config=config,
    )


if __name__ == "__main__":
    main()
