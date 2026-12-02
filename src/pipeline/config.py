# NOTICE: This file utilizes configurations derived from: https://huggingface.co/nvidia/NV-Generate-CT
# Licensed by NVIDIA Corporation under the NVIDIA Open Model License.

from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

import torch

from src.pipeline.stages import PIPELINE_STAGES, PipelineStage

ModelType = Literal["image_flow", "pca"]

MODEL_TYPE = get_args(ModelType)


@dataclass
class TestingConfig:
    """
    Store configuration for the CT image-to-image testing pipeline.

    This configuration is intended for testing and inference only and supports
    both MAISI flow-based image generation (`"image_flow"`) and
    Atlas-space PCA DVF-based generation (`"pca"`).

    Assumptions
    -----------
    - This class lives inside the `src/` package.
    - Full CT data is stored in:
        src/data_full/CT/Patient_x/...
    - Each patient folder contains longitudinal CT fractions:
        Patient_<id>_fraction_1_.nii.gz
        Patient_<id>_fraction_2_.nii.gz
        ...
    - Fraction 1 is treated as the planning CT (conditioning CT).
    - The pipeline preprocesses CTs, encodes them into latent representations
      (MAISI) or Planning-to-Atlas DVFs (PCA), generates synthetic CT variants,
      and evaluates the generated outputs.
    - Model weights and PCA artifacts are by default stored in:
        src/pipeline/weights/

    Pipeline stages
    ---------------
    1. Prepare CT data for inference.
    2. Encode CTs into latent space (MAISI) or Planning-to-Atlas DVFs (PCA).
    3. Generate synthetic CT variants via rectified flow or PCA DVF sampling.
    4. Save generated outputs and evaluation metrics.

    Parameters
    ----------
    data_root : Path
        Root directory containing project data.

    output_root : Path
        Root directory for all pipeline outputs.

    evaluation_split : Literal["test", "val"]
        Dataset split evaluated by the pipeline. When set to ``"val"``,
        default split-specific output directories are redirected from
        ``test`` to ``val``.

    validation_fold : int
        Validation fold index used when selecting validation patients from
        the dataset split JSON.

    model_type : Literal["image_flow", "pca"]
        Generative model mode used during encoding and generation.

    weights_dir : Path
        Directory containing MAISI model weights and PCA artifacts.

    cts_per_patient : int
        Number of synthetic CTs generated per patient.

    steps : int
        Number of rectified-flow sampling steps.

    latent_scale : float
        Scaling factor applied to latent representations.

    device : str
        Device used for model inference ("cuda" or "cpu").

    spacing : tuple[float, float, float]
        Target voxel spacing used during preprocessing and DVF registration.

    data_min : float
        Minimum CT intensity value used for normalization and clipping.

    data_max : float
        Maximum CT intensity value used for normalization and clipping.

    target_image_size : tuple[int, int, int]
        Target image size (height, width, depth) after preprocessing.

    chunk_size_encoder : int
        Core sliding-window chunk size used during VAE encoding.

    chunk_size_decoder : int
        Core sliding-window chunk size used during VAE decoding.

    halo_encoder : int
        Halo size added around encoder chunks to remove boundary artifacts.

    halo_decoder : int
        Halo size added around decoder chunks to remove boundary artifacts.

    encoder_decoder_factor : int
        Spatial scaling factor of the VAE encoder.
        Converts image space to latent space.

    use_lpips : bool
        Whether to calculate the LPIPS metric during evaluation.

    lpips_net : Literal["alex", "vgg", "squeeze"]
        Backbone network to use for LPIPS calculation.

    max_lpips_slices : int
        Maximum number of slices to use for LPIPS calculation per volume.

    use_structure_metrics : bool
        Whether to calculate structure-based metrics during evaluation.

    structure_labels : list[int]
        Integer label values identifying the structures to include in
        structure-based metrics.

    structure_registration_iterations : int
        Number of iterations used by the demons registration filter when
        aligning fixed and generated CTs for structure evaluation.

    structure_registration_sigma : float
        Gaussian smoothing standard deviation used by the demons registration
        filter during structure evaluation.

    structure_registration_shrink_factors : list[float]
        Per-level shrink factors used for multiscale structure registration,
        ordered from coarse to fine resolution.

    structure_registration_smoothing_sigmas : list[float]
        Per-level smoothing sigmas used for multiscale structure registration,
        ordered from coarse to fine resolution.

    use_dose_metrics : bool
        Parent switch for all dose evaluation, including robust recalculations.
        Dose generation is requested independently through generate_robust_doses.

    use_base_dose_smoke_test : bool
        Whether to evaluate the clinical fraction-1 dose on the original and
        generated-anatomy structures. Enabled by default and does not require
        predicted doses.

    use_scenario_robustness : bool
        Whether to evaluate candidate doses across generated anatomies when
        predicted doses are available. Disabled by default.

    use_original_anatomy_comparison : bool
        Whether to compare a candidate dose with the clinical dose on the
        original fraction-1 structures. Disabled by default.

    dose_dvh_bin_width : float
        Dose-bin width in Gy for cumulative DVH output.

    dose_dx_volume_percents : list[float]
        Volume percentages used for Dx metrics.

    dose_vx_thresholds : list[float]
        Dose thresholds in Gy used for Vx metrics.

    use_dose_structure_warping : bool
        Whether dose metrics should try to warp planning structures into
        generated-dose space when a matching generated CT is available.

    generate_robust_doses : bool
        Generate OpenTPS doses in the CLI's ``evaluate`` and ``dose-evaluate``
        stages, independently of ``use_dose_metrics``. Defaults to false.
        The ``all`` and ``dose-generate`` stages always generate doses.

    vae_config : dict | None
        VAE architecture configuration.
        If None, a default MAISI configuration is used.

    rflow_config : dict | None
        Rectified flow U-Net configuration.
        If None, a default MAISI configuration is used.

    scheduler_config : dict | None
        Sampling scheduler configuration.
        If None, a default configuration is used.

    path_overrides : dict[str, Path] | None
        Optional overrides for derived path attributes, keyed by attribute name
        (for example, ``{"dose_root": Path("custom/doses")}``). Derived paths
        are not direct constructor arguments. Overrides are applied before
        input validation and output directory creation.

    validate_paths : bool
        Whether filesystem paths should be validated during initialization.

    stage : Literal["prepare", "encode", "generate", "evaluate", "dose-generate", "dose-evaluate", "all"]
        Stage whose inputs are validated. Defaults to evaluation for notebook
        callers; the CLI supplies its selected stage explicitly.

    Attributes
    ----------
    The following paths are derived during initialization. Customize them with
    ``path_overrides``; they are not direct constructor parameters.

    ct_root : Path
        Directory containing patient CT folders.

    structures_root : Path
        Directory containing patient structure-label folders used for
        structure-based evaluation metrics.

    dose_root : Path
        Directory containing ground-truth/reference dose distributions.

    data_dict_path : Path
        Path to the dataset split JSON file.

    opentps_config_path : Path
        Machine, prescription and scenario settings required for generation.
        Defaults to configs/opentps.json. Providing a path alone does not enable
        generation or evaluation. Customize it through path_overrides.

    processed_ct_dir : Path
        Directory containing preprocessed CT data.

    latent_ct_dir : Path
        Directory containing encoded latent representations.

    atlas_dvf_dir : Path
        Directory containing encoded Planning-to-Atlas DVFs for PCA generation.

    generated_ct_dir : Path
        Directory containing generated CT images.

    predicted_dose_dir : Path
        Directory containing model-predicted dose distributions to compare
        against reference doses.

    robust_dose_dir : Path
        Directory containing generated OpenTPS plans, doses and their manifest.

    warped_structure_cache_dir : Path
        Directory for mask files indexed only during the current evaluation run.

    metrics_dir : Path
        Directory containing evaluation metrics.

    logs_dir : Path
        Directory containing pipeline logs.

    vae_weight_path : Path
        Path to the MAISI VAE checkpoint.

    rflow_weight_path : Path
        Path to the MAISI rectified flow checkpoint.

    pca_model_dir : Path
        Directory containing the trained PCA model (`meta_and_mean.pt`,
        `components/`, and `atlas.pt`).

    Raises
    ------
    FileNotFoundError
        If required input data or model checkpoints are missing.

    ValueError
        If inference parameters are invalid or a path override key is unknown.

    Notes
    -----
    The pipeline uses a custom sliding-window implementation based on
    chunk extraction with halo overlap. The depth dimension is processed
    as a whole, while sliding is performed only across height and width.

    Output directories are automatically created during initialization.
    This class stores and validates configuration values only and does
    not load data or models.
    """

    # Derived paths are assigned in __post_init__ before validation.
    # Data paths
    data_root: Path = Path("src/data_full")
    ct_root: Path = field(init=False)
    structures_root: Path = field(init=False)
    dose_root: Path = field(init=False)
    data_dict_path: Path = field(init=False)
    opentps_config_path: Path = field(init=False)

    # Output paths
    output_root: Path = Path("RESULTS/MAISI_TESTING")
    evaluation_split: Literal["test", "val"] = "test"
    validation_fold: int = 0

    processed_ct_dir: Path = field(init=False)
    latent_ct_dir: Path = field(init=False)
    atlas_dvf_dir: Path = field(init=False)
    generated_ct_dir: Path = field(init=False)
    predicted_dose_dir: Path = field(init=False)
    robust_dose_dir: Path = field(init=False)
    warped_structure_cache_dir: Path = field(init=False)
    metrics_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)

    # Model selection & weights
    model_type: ModelType = "image_flow"
    weights_dir: Path = Path("src/pipeline/weights")

    vae_weight_path: Path = field(init=False)
    rflow_weight_path: Path = field(init=False)
    pca_model_dir: Path = field(init=False)

    # Inference config
    cts_per_patient: int = 1
    steps: int = 30
    latent_scale: float = 1.949401
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    # MAISI-specific config
    spacing: tuple[float, float, float] = (1.171875, 1.171875, 3.0)

    # CT intensity normalization range
    data_min: float = -1000.0
    data_max: float = 1500.0

    # Target image size after preprocessing (height, width, depth)
    target_image_size: tuple[int, int, int] = (512, 512, 128)

    # Custom sliding-window inference
    # Chunk size c means the sliding window is c x c x d,
    # where d is the full image / latent depth.
    chunk_size_encoder: int = 128
    chunk_size_decoder: int = 32

    # Halos allow the sliding window to be lossless.
    halo_encoder: int = 8
    halo_decoder: int = 2

    # MAISI VAE spatial scaling factor.
    # Encoder: image space -> latent space, /4
    # Decoder: latent space -> image space, *4
    encoder_decoder_factor: int = 4

    # Lpips arguments
    use_lpips: bool = True
    lpips_net: Literal["alex", "vgg", "squeeze"] = "alex"
    max_lpips_slices: int = 16

    # Structure metric arguments
    use_structure_metrics: bool = True
    structure_labels: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    structure_registration_iterations: int = 120
    structure_registration_sigma: float = 0.6
    structure_registration_shrink_factors: list[float] = field(default_factory=lambda: [16, 8, 4, 2])
    structure_registration_smoothing_sigmas: list[float] = field(default_factory=lambda: [16, 8, 4, 2])

    # Dose metric arguments
    use_dose_metrics: bool = True
    use_base_dose_smoke_test: bool = True
    use_scenario_robustness: bool = False
    use_original_anatomy_comparison: bool = False
    dose_dvh_bin_width: float = 1.0
    dose_dx_volume_percents: list[float] = field(default_factory=lambda: [2.0, 5.0, 50.0, 95.0, 98.0])
    dose_vx_thresholds: list[float] = field(default_factory=lambda: [5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0])
    use_dose_structure_warping: bool = True
    # Generation is independent of evaluation; the JSON supplies planning inputs
    generate_robust_doses: bool = False

    # Model configs (custom if needed, otherwise defaults are set in __post_init__)
    vae_config: dict[str, Any] | None = None
    rflow_config: dict[str, Any] | None = None
    scheduler_config: dict[str, Any] | None = None

    # Optional constructor inputs for overriding derived paths.
    path_overrides: InitVar[dict[str, Path] | None] = None

    # Validation settings
    validate_paths: bool = True
    stage: PipelineStage = "evaluate"

    def __post_init__(self, path_overrides: dict[str, Path] | None) -> None:
        """
        Initialize default model configurations, create output directories,
        and validate basic pipeline settings.

        This method is called automatically by the dataclass immediately after
        object creation.

        It performs four tasks in order:
        - derives paths from instance roots and applies path overrides
        - fills missing model/scheduler configs with defaults
        - validates paths and inference parameters
        - creates output directories if they do not exist

        Raises
        ------
        FileNotFoundError
            If required input data paths or model weight files do not exist.

        ValueError
            If inference settings are invalid or a path override key is unknown.
        """

        self._set_default_paths(path_overrides)
        self._set_default_vae_config()
        self._set_default_rflow_config()
        self._set_default_scheduler_config()

        self._validate_inference_settings()
        if self.validate_paths:
            self._validate_paths()
            self.validate_intermediate_inputs(self.stage)
        self._create_output_dirs()

    def _set_default_paths(self, path_overrides: dict[str, Path] | None) -> None:
        """
        Assign derived path attributes from instance roots and explicit overrides.

        Derives CT, structure, dose, and split JSON paths from ``data_root``;
        checkpoint and PCA model paths from ``weights_dir``; and output paths
        from ``output_root``. Processed CT, latent, atlas DVF, generated CT,
        predicted dose, robust dose, warped structure cache, and metrics
        directories also include ``evaluation_split``. The logs directory is
        shared across splits.

        Parameters
        ----------
        path_overrides : dict[str, Path] | None
            Optional mapping from derived attribute names to replacement paths.
            Supported keys are ``ct_root``, ``structures_root``, ``dose_root``,
            ``data_dict_path``, ``processed_ct_dir``, ``latent_ct_dir``,
            ``atlas_dvf_dir``, ``generated_ct_dir``, ``predicted_dose_dir``,
            ``robust_dose_dir``, ``warped_structure_cache_dir``, ``metrics_dir``,
            ``logs_dir``, ``vae_weight_path``, ``rflow_weight_path``,
            ``pca_model_dir``, and ``opentps_config_path``.
            Values are assigned exactly as supplied, without adding a root
            or evaluation split. None or an empty mapping uses all defaults.

        Raises
        ------
        ValueError
            If the mapping contains an unsupported attribute name. All keys
            are checked before any derived path attributes are assigned.

        Notes
        -----
        Called during initialization before input validation and output
        directory creation. The default OpenTPS path is configs/opentps.json. The
        path can be replaced through path_overrides. This
        method does not create directories or validate the selected paths. Each call
        recalculates all derived paths, replacing their previous values. Changing
        a root or split afterward does not automatically recalculate derived paths.
        """

        default_paths = {
            "ct_root": self.data_root / "CT",
            "structures_root": self.data_root / "STRUCTURES",
            "dose_root": self.data_root / "DOSES",
            "data_dict_path": self.data_root / "data_dict.json",
            "logs_dir": self.output_root / "logs",
            "vae_weight_path": self.weights_dir / "autoencoder.pt",
            "rflow_weight_path": self.weights_dir / "diff_unet.pt",
            "pca_model_dir": self.weights_dir / "pca",
            "opentps_config_path": Path("configs/opentps.json"),
        }

        split_directories = {
            "processed_ct_dir": "processed_ct",
            "latent_ct_dir": "latents",
            "atlas_dvf_dir": "atlas_dvf",
            "generated_ct_dir": "generated_ct",
            "predicted_dose_dir": "predicted_dose",
            "robust_dose_dir": "robust_dose",
            "warped_structure_cache_dir": "warped_structure_masks",
            "metrics_dir": "metrics",
        }
        for attribute, directory in split_directories.items():
            default_paths[attribute] = self.output_root / directory / self.evaluation_split

        if path_overrides is not None:
            unknown_paths = path_overrides.keys() - default_paths.keys()
            if unknown_paths:
                raise ValueError(f"Unknown path overrides: {sorted(unknown_paths)}")
            default_paths.update(path_overrides)

        for attribute, path in default_paths.items():
            setattr(self, attribute, path)

    def _create_output_dirs(self) -> None:
        """
        Create the configured pipeline output directories and missing parents.

        Creates ``output_root``, ``processed_ct_dir``, ``latent_ct_dir``,
        ``atlas_dvf_dir``, ``generated_ct_dir``, ``predicted_dose_dir``,
        ``robust_dose_dir``, ``warped_structure_cache_dir``, ``metrics_dir``,
        and ``logs_dir``. Uses the resolved instance paths, including explicit
        path overrides.

        Raises
        ------
        OSError
            If a directory cannot be created, for example because permission
            is denied or a file occupies a required directory path.

        Notes
        -----
        Called during initialization after path resolution and validation.
        All output directories are created regardless of the selected stage
        or enabled metrics, including when ``validate_paths`` is false.
        Existing directories and their contents are preserved. If creation
        fails, directories already created by this call remain on disk.
        """

        self.output_root.mkdir(parents=True, exist_ok=True)
        self.processed_ct_dir.mkdir(parents=True, exist_ok=True)
        self.latent_ct_dir.mkdir(parents=True, exist_ok=True)
        self.atlas_dvf_dir.mkdir(parents=True, exist_ok=True)
        self.generated_ct_dir.mkdir(parents=True, exist_ok=True)
        self.predicted_dose_dir.mkdir(parents=True, exist_ok=True)
        self.robust_dose_dir.mkdir(parents=True, exist_ok=True)
        self.warped_structure_cache_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def _validate_paths(self) -> None:
        """
        Validate only inputs consumed by the configured stage and model type.

        Raises
        ------
        FileNotFoundError
            If inputs or model artifacts required by the selected stage and
            ``model_type`` are missing.

        ValueError
            If ``stage`` is not a supported pipeline stage.

        Notes
        -----
        Preparation requires raw CT directories.
        For ``model_type == "image_flow"``, encoding requires the
        VAE checkpoint and generation requires both VAE and rectified-flow
        checkpoints.
        For ``model_type == "pca"``, encoding requires ``pca_model_dir`` and
        ``atlas.pt``, while generation requires ``pca_model_dir``,
        ``meta_and_mean.pt``, and ``components/``.
        Evaluation requires structures when structure or dose metrics are enabled.
        Dose metrics require a clinical dose root only when no robust-dose
        manifest exists and robust-dose generation is not requested.
        ``all`` combines these requirements. Preparation creates its split from
        CT paths, so an existing split JSON or default weights directory is not
        required. Intermediate files are checked separately before outputs are
        created.
        """

        if self.stage not in PIPELINE_STAGES:
            raise ValueError(f"Unsupported pipeline stage: {self.stage}")

        if self.stage in {"prepare", "all"} and not self.data_root.exists():
            raise FileNotFoundError(f"Data root does not exist: {self.data_root}")

        if self.stage in {"prepare", "all"} and not self.ct_root.exists():
            raise FileNotFoundError(f"CT root does not exist: {self.ct_root}")

        needs_planning = self.stage in {"all", "dose-generate"} or (
            self.stage in {"evaluate", "dose-evaluate"} and self.generate_robust_doses
        )
        if needs_planning:
            if not self.opentps_config_path.is_file():
                raise FileNotFoundError(f"OpenTPS configuration does not exist: {self.opentps_config_path}")
        if needs_planning and not self.ct_root.is_dir():
            raise FileNotFoundError(f"Raw CT root does not exist: {self.ct_root}")
        needs_evaluation = self.stage in {"evaluate", "dose-evaluate", "all"}
        needs_structures = (
            needs_planning
            or (needs_evaluation and self.use_dose_metrics)
            or (self.stage in {"evaluate", "all"} and self.use_structure_metrics)
        )
        if needs_structures and not self.structures_root.is_dir():
            raise FileNotFoundError(f"STRUCTURES root does not exist: {self.structures_root}")

        if (
            needs_evaluation
            and self.use_dose_metrics
            and not needs_planning
            and not (self.robust_dose_dir / "manifest.json").is_file()
            and not self.dose_root.exists()
        ):
            raise FileNotFoundError(
                "Dose evaluation has neither an existing robust-dose manifest "
                f"({self.robust_dose_dir / 'manifest.json'}) nor an existing clinical dose root "
                f"({self.dose_root}), and robust-dose generation is disabled. "
                "Provide one of these inputs or enable robust-dose generation."
            )

        # Preparation builds the split from raw CTs; it does not read the JSON.
        # Check model artifacts directly according to model_type so custom paths need no unused weights.
        if self.model_type == "image_flow":
            if self.stage in {"encode", "generate", "all"} and not self.vae_weight_path.is_file():
                raise FileNotFoundError(f"VAE weight file does not exist: {self.vae_weight_path}")

            if self.stage in {"generate", "all"} and not self.rflow_weight_path.is_file():
                raise FileNotFoundError(f"Rectified flow weight file does not exist: {self.rflow_weight_path}")
        elif self.model_type == "pca":
            if self.stage in {"encode", "generate", "all"} and not self.pca_model_dir.is_dir():
                raise FileNotFoundError(f"PCA model directory does not exist: {self.pca_model_dir}")

            if self.stage in {"encode", "all"} and not (self.pca_model_dir / "atlas.pt").is_file():
                raise FileNotFoundError(f"Atlas CT file does not exist: {self.pca_model_dir / 'atlas.pt'}")

            if self.stage in {"generate", "all"}:
                meta_path = self.pca_model_dir / "meta_and_mean.pt"
                comp_dir = self.pca_model_dir / "components"
                if not meta_path.is_file():
                    raise FileNotFoundError(f"PCA metadata file does not exist: {meta_path}")
                if not comp_dir.is_dir():
                    raise FileNotFoundError(f"PCA components directory does not exist: {comp_dir}")

    def validate_intermediate_inputs(self, stage: PipelineStage) -> None:
        """
        Check existing inputs for a standalone stage before clearing outputs.

        Preparation and ``all`` produce their intermediate inputs during the
        run. For ``generate``, MAISI/diffusion checks ``latent_ct_dir`` while
        PCA checks ``atlas_dvf_dir`` and prepared planning CTs in
        ``processed_ct_dir``. Evaluation permits an empty reference CT directory
        only when dose generation is disabled. Every standalone stage requesting
        dose generation requires prepared CTs. Scenario-specific requirements are
        checked by the planning input collector.

        Raises
        ------
        FileNotFoundError
            If a required intermediate directory does not exist.
        
        ValueError
            If no required intermediate tensor files are present.
        """

        generate_requirement = (
            (self.atlas_dvf_dir, "*.pt", "encode")
            if self.model_type == "pca"
            else (self.latent_ct_dir, "*.pt", "encode")
        )
        requirements = {
            "encode": (self.processed_ct_dir, "*fraction_1_*.pt", "prepare"),
            "generate": generate_requirement,
            "evaluate": (self.generated_ct_dir, "**/*.pt", "generate"),
        }

        if stage in requirements:
            directory, pattern, prerequisite = requirements[stage]
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Intermediate input directory does not exist: {directory}. Run '{prerequisite}' first"
                )
            if not any(path.is_file() for path in directory.glob(pattern)):
                raise ValueError(
                    f"No required intermediate CT tensors found in: {directory}. Run '{prerequisite}' first"
                )
        
        if stage == "generate" and self.model_type == "pca":
            if not self.processed_ct_dir.is_dir():
                raise FileNotFoundError(
                    f"Prepared CT directory does not exist: {self.processed_ct_dir}; run 'prepare' first"
                )
            if not any(path.is_file() for path in self.processed_ct_dir.glob("*fraction_1_*.pt")):
                raise ValueError(
                    f"No prepared planning CTs (*fraction_1_*.pt) found in: {self.processed_ct_dir}; "
                    "run 'prepare' first"
                )
        
        if stage == "evaluate" and not self.processed_ct_dir.is_dir():
            raise FileNotFoundError(f"Reference CT directory does not exist: {self.processed_ct_dir}")
        
        needs_planning = stage == "dose-generate" or (
            stage in {"evaluate", "dose-evaluate"} and self.generate_robust_doses
        )
        if needs_planning:
            if not self.processed_ct_dir.is_dir():
                raise FileNotFoundError(
                    f"Prepared CT directory does not exist: {self.processed_ct_dir}; run 'prepare' first"
                )
            if not any(path.is_file() for path in self.processed_ct_dir.rglob("*.pt")):
                raise ValueError(f"No prepared CTs in {self.processed_ct_dir}; run 'prepare' first")

    def _validate_inference_settings(self) -> None:
        """
        Validate basic inference and image-processing settings.

        Raises
        ------
        ValueError
            If inference settings are invalid.
        """

        if self.model_type not in MODEL_TYPE:
            raise ValueError(f"`model_type` must be one of: {MODEL_TYPE}. Got {self.model_type}")

        if self.cts_per_patient < 1:
            raise ValueError("`cts_per_patient` must be at least 1")

        if self.steps < 1:
            raise ValueError("`steps` must be at least 1")

        if self.evaluation_split not in {"test", "val"}:
            raise ValueError(f"`evaluation_split` must be either 'test' or 'val'. Got {self.evaluation_split}")

        if self.validation_fold < 0:
            raise ValueError("`validation_fold` must be non-negative")

        if self.latent_scale <= 0:
            raise ValueError("`latent_scale` must be greater than 0")

        if self.device not in {"cuda", "cpu"}:
            raise ValueError("`device` must be either 'cuda' or 'cpu'")

        if len(self.spacing) != 3:
            raise ValueError("`spacing` must contain exactly 3 values")

        if any(value <= 0 for value in self.spacing):
            raise ValueError("All `spacing` values must be greater than 0")

        if self.data_min >= self.data_max:
            raise ValueError(
                f"`data_min` must be smaller than `data_max`. Got data_min={self.data_min}, data_max={self.data_max}"
            )

        if self.chunk_size_encoder <= 0:
            raise ValueError("`chunk_size_encoder` must be greater than 0")

        if self.chunk_size_decoder <= 0:
            raise ValueError("`chunk_size_decoder` must be greater than 0")

        if self.halo_encoder < 0:
            raise ValueError("`halo_encoder` must be non-negative")

        if self.halo_decoder < 0:
            raise ValueError("`halo_decoder` must be non-negative")

        if self.encoder_decoder_factor <= 0:
            raise ValueError("`encoder_decoder_factor` must be greater than 0")

        if self.chunk_size_encoder % self.encoder_decoder_factor != 0:
            raise ValueError(
                "`chunk_size_encoder` must be divisible by `encoder_decoder_factor`. "
                f"Got chunk_size_encoder={self.chunk_size_encoder}, "
                f"encoder_decoder_factor={self.encoder_decoder_factor}"
            )

        if len(self.target_image_size) != 3:
            raise ValueError(
                f"`target_image_size` must contain exactly 3 values (H, W, D). Got {self.target_image_size}"
            )

        if any(size <= 0 for size in self.target_image_size):
            raise ValueError(f"`target_image_size` values must be greater than 0. Got {self.target_image_size}")

        if self.target_image_size[0] % self.encoder_decoder_factor != 0:
            raise ValueError(
                "Target image height must be divisible by "
                f"`encoder_decoder_factor`. Got height={self.target_image_size[0]}, "
                f"encoder_decoder_factor={self.encoder_decoder_factor}"
            )

        if self.target_image_size[1] % self.encoder_decoder_factor != 0:
            raise ValueError(
                "Target image width must be divisible by "
                f"`encoder_decoder_factor`. Got width={self.target_image_size[1]}, "
                f"encoder_decoder_factor={self.encoder_decoder_factor}"
            )

        if self.target_image_size[2] % self.encoder_decoder_factor != 0:
            raise ValueError(
                "Target image depth must be divisible by "
                f"`encoder_decoder_factor`. Got depth={self.target_image_size[2]}, "
                f"encoder_decoder_factor={self.encoder_decoder_factor}"
            )

        if self.max_lpips_slices < 1:
            raise ValueError("`max_lpips_slices` must be at least 1")

        if self.lpips_net not in {"alex", "vgg", "squeeze"}:
            raise ValueError(f"`lpips_net` must be one of: 'alex', 'vgg', 'squeeze'. Got {self.lpips_net}")

        if len(self.structure_labels) == 0:
            raise ValueError("`structure_labels` cannot be empty")

        if any(label < 0 for label in self.structure_labels):
            raise ValueError(f"`structure_labels` must be non-negative. Got {self.structure_labels}")

        if self.structure_registration_iterations < 1:
            raise ValueError("`structure_registration_iterations` must be at least 1")

        if self.structure_registration_sigma < 0:
            raise ValueError("`structure_registration_sigma` must be non-negative")

        if len(self.structure_registration_shrink_factors) != len(self.structure_registration_smoothing_sigmas):
            raise ValueError(
                "`structure_registration_shrink_factors` and "
                "`structure_registration_smoothing_sigmas` must have the same length"
            )

        if any(value <= 1 for value in self.structure_registration_shrink_factors):
            raise ValueError("All `structure_registration_shrink_factors` values must be greater than 1")

        if any(value < 0 for value in self.structure_registration_smoothing_sigmas):
            raise ValueError("All `structure_registration_smoothing_sigmas` values must be non-negative")

        if self.dose_dvh_bin_width <= 0:
            raise ValueError("`dose_dvh_bin_width` must be greater than 0")

        if len(self.dose_dx_volume_percents) == 0:
            raise ValueError("`dose_dx_volume_percents` cannot be empty")

        if any(value < 0 or value > 100 for value in self.dose_dx_volume_percents):
            raise ValueError(
                f"`dose_dx_volume_percents` values must be in [0, 100]. Got {self.dose_dx_volume_percents}"
            )

        if len(self.dose_vx_thresholds) == 0:
            raise ValueError("`dose_vx_thresholds` cannot be empty")

        if any(value < 0 for value in self.dose_vx_thresholds):
            raise ValueError(f"`dose_vx_thresholds` values must be non-negative. Got {self.dose_vx_thresholds}")

    def _set_default_vae_config(self) -> None:
        """
        Set default MAISI VAE configuration if no custom config was provided.
        """

        if self.vae_config is None:
            self.vae_config = {
                "spatial_dims": 3,
                "in_channels": 1,
                "out_channels": 1,
                "latent_channels": 4,
                "num_channels": [64, 128, 256],
                "num_res_blocks": [2, 2, 2],
                "norm_num_groups": 32,
                "norm_eps": 1e-06,
                "attention_levels": [False, False, False],
                "with_encoder_nonlocal_attn": False,
                "with_decoder_nonlocal_attn": False,
                "use_checkpointing": False,
                "use_convtranspose": False,
                "norm_float16": False,
                "num_splits": 1,
                "dim_split": 0,
                "save_mem": False,
            }

    def _set_default_rflow_config(self) -> None:
        """
        Set default MAISI rectified flow U-Net configuration if no custom config
        was provided.
        """

        if self.rflow_config is None:
            self.rflow_config = {
                "spatial_dims": 3,
                "in_channels": 8,
                "out_channels": 4,
                "num_channels": [64, 128, 256, 512],
                "attention_levels": [False, False, True, True],
                "num_head_channels": [0, 0, 32, 32],
                "num_res_blocks": 2,
                "use_flash_attention": True,
                "include_top_region_index_input": False,
                "include_bottom_region_index_input": False,
                "include_spacing_input": True,
                "num_class_embeds": 128,
                "resblock_updown": True,
                "include_fc": True,
            }

    def _set_default_scheduler_config(self) -> None:
        """
        Set default scheduler configuration if no custom config was provided.
        """

        if self.scheduler_config is None:
            self.scheduler_config = {
                "num_train_timesteps": 1000,
                "use_discrete_timesteps": False,
                "use_timestep_transform": True,
                "sample_method": "uniform",
                "base_img_size_numel": 128 * 128 * 32,
            }
