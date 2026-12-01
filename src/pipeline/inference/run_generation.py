import glob
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from monai.apps.generation.maisi.networks.autoencoderkl_maisi import (
    AutoencoderKlMaisi,
)
from monai.apps.generation.maisi.networks.diffusion_model_unet_maisi import (
    DiffusionModelUNetMaisi,
)
from monai.data import ThreadDataLoader  # type: ignore[attr-defined]
from monai.data.dataset import Dataset as MonaiDataset
from monai.networks.schedulers import RFlowScheduler  # type: ignore[attr-defined]
from torch.utils.data import Dataset as TorchDataset
from tqdm import tqdm

from src.data_utils import sliding_window_inference
from src.pca_registration import invert_dvf, warp_field_with_dvf
from src.pipeline.config import MaisiTestingConfig
from src.pipeline.helpers.helpers_general import clean_pipeline_memory, clear_directory_contents, load_tensor
from src.pipeline.inference.encode_data import load_vae_model
from src.tensor_io import save_pt


@dataclass
class PatientConditionDataset(TorchDataset[tuple[torch.Tensor, str]]):
    """
    Dataset for loading patient-level `.pt` condition tensors (latents or DVFs).

    Assumptions:
    - `root_dir` contains `.pt` files produced by `encode_data(config)`.
    - File names follow the patient/fraction naming convention, e.g.:
        Patient_1_fraction_1_.pt
    - Fraction 1 is the planning CT condition.

    Parameters
    ----------
    root_dir : Path
        Directory containing encoded planning CT tensors (latents or DVFs).

    samples : list[str]
        List of `.pt` tensor paths. This is initialized automatically
        in `__post_init__`.

    Raises
    ------
    FileNotFoundError
        If `root_dir` does not exist.

    ValueError
        If no `.pt` files are found.
    """

    root_dir: Path
    samples: list[str] = field(init=False)

    def __post_init__(self) -> None:
        """
        Validate the directory and collect `.pt` files.
        """

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Condition directory does not exist: {self.root_dir}")

        self.samples = sorted(glob.glob(str(self.root_dir / "*.pt")))

        if len(self.samples) == 0:
            raise ValueError(f"No `.pt` files found in: {self.root_dir}. Run `encode_data(config)` first")

    def __len__(self) -> int:
        """
        Return the number of condition tensors.
        """

        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        """
        Load one condition tensor.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        data : torch.Tensor
            Loaded condition tensor.

        path : str
            Path to the loaded tensor.
        """

        path = self.samples[idx]
        data = torch.load(path, weights_only=True)

        return data, path


def postprocess_ct(
    ct_normalized: torch.Tensor,
    config: MaisiTestingConfig,
) -> torch.Tensor:
    """
    Map a normalized `[0, 1]` CT tensor back into the configured physical HU range.

    Applies the inverse min-max scaling defined by `config.data_min` and
    `config.data_max`, clamps values to `[config.data_min, config.data_max]`,
    rounds to the nearest integer, and casts the tensor to `torch.int32`.

    Assumptions:
    - `ct_normalized` contains CT intensities normalized to `[0, 1]` using:
      `x_norm = (CT - config.data_min) / (config.data_max - config.data_min)`.
    - The inverse transformation is:
      `CT = (config.data_max - config.data_min) * ct_normalized + config.data_min`.

    Parameters
    ----------
    ct_normalized : torch.Tensor
        Normalized CT tensor with values nominally in `[0, 1]`.

    config : MaisiTestingConfig
        Configuration object providing `data_min` and `data_max` intensity bounds.

    Returns
    -------
    postprocessed_ct : torch.Tensor
        Integer CT tensor clamped to `[config.data_min, config.data_max]`
        and rounded to the nearest integer (`torch.int32`).
    """

    return (
        torch.clamp(
            (config.data_max - config.data_min) * ct_normalized + config.data_min,
            min=config.data_min,
            max=config.data_max,
        )
        .round()
        .int()
    )


def load_rflow_model(
    config: MaisiTestingConfig,
    device: torch.device,
) -> DiffusionModelUNetMaisi:
    """
    Load the MAISI Rectified Flow model.

    Assumptions
    -----------
    - The checkpoint already contains weights adapted for conditional generation.
    - The first convolution already expects 8 input channels:
        4 channels for the sampled latent noise
        4 channels for the planning CT latent condition
    - No manual 4-channel to 8-channel weight expansion is performed here.

    Parameters
    ----------
    config : MaisiTestingConfig
        Configuration object containing the rectified flow model config and
        checkpoint path.

    device : torch.device
        Device on which the model should be loaded.

    Returns
    -------
    model : DiffusionModelUNetMaisi
        Loaded MAISI rectified flow model in evaluation mode.

    Raises
    ------
    ValueError
        If `config.rflow_config` is None.

    FileNotFoundError
        If the rectified flow checkpoint file does not exist.

    RuntimeError
        If the checkpoint does not match the model architecture.
    """

    if config.rflow_config is None:
        raise ValueError("`config.rflow_config` cannot be None. Provide a valid rectified flow model configuration")

    if not config.rflow_weight_path.exists():
        raise FileNotFoundError(f"Rectified flow checkpoint does not exist: {config.rflow_weight_path}")

    model = DiffusionModelUNetMaisi(**config.rflow_config).to(device)

    state_dict = torch.load(
        config.rflow_weight_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def decode_latent_to_ct(
    z_t: torch.Tensor,
    vae_model: AutoencoderKlMaisi,
    config: MaisiTestingConfig,
) -> torch.Tensor:
    """
    Decode a generated latent tensor back into CT image space.

    The latent tensor is decoded using the MAISI VAE decoder with
    sliding-window inference. The decoded image is then mapped back from
    the normalized range [0, 1] to the CT intensity range defined in the
    pipeline configuration.

    Assumptions:
    - `z_t` is a generated latent tensor.
    - `vae_model.decode` maps latent tensors back to normalized CT space.
    - CT intensities were previously scaled from
    [`config.data_min`, `config.data_max`] to [0, 1].
    - The inverse transformation is:
        CT = (config.data_max - config.data_min) * x + config.data_min

    Parameters
    ----------
    z_t : torch.Tensor
        Generated latent tensor to decode.

    vae_model : AutoencoderKlMaisi
        Loaded MAISI VAE model.

    config : MaisiTestingConfig
        Configuration object containing decoder window size, inference settings,
        and CT intensity range values.

    Returns
    -------
    reconstructed_ct : torch.Tensor
        Generated CT tensor mapped back to the configured CT intensity range and
        clipped to [`config.data_min`, `config.data_max`].
    """

    reconstructed_ct = sliding_window_inference(
        image=z_t,
        chunk_size=config.chunk_size_decoder,
        halo_size=config.halo_decoder,
        model=vae_model.decode,
        model_type="decoder",
        factor=config.encoder_decoder_factor,
    )

    return postprocess_ct(reconstructed_ct, config)


def generate_image_flow_cts(config: MaisiTestingConfig) -> None:
    """
    Generate CT variants from planning CT latent conditions.

    This function:
    - clears `config.generated_ct_dir`
    - loads the VAE decoder
    - loads the rectified flow model
    - loads latent planning CT tensors from `config.latent_ct_dir`
    - samples random latent noise
    - conditions generation on the planning CT latent
    - decodes generated latents back to CT space
    - saves generated CT tensors to `config.generated_ct_dir`

    Assumptions:
    - `encode_latents(config)` has already been run.
    - `config.latent_ct_dir` contains `.pt` latent tensors.
    - Each latent filename contains `_fraction_`, e.g.:
        Patient_1_fraction_1_.pt
    - The rectified flow model expects concatenated input:
        [noise_latent, condition_latent]
    - The RFlow checkpoint is already compatible with the current
      conditional model architecture.

    Parameters
    ----------
    config : MaisiTestingConfig
        Pipeline configuration containing paths, model configs, scheduler
        settings, and inference parameters.

    Raises
    ------
    ValueError
        If scheduler config is missing required settings.

    OSError
        If the generated CT output directory cannot be cleared.
    """

    device = torch.device(config.device)

    if config.scheduler_config is None:
        raise ValueError("`config.scheduler_config` cannot be None")

    if "base_img_size_numel" not in config.scheduler_config:
        raise ValueError("`config.scheduler_config` must contain 'base_img_size_numel'")

    config.validate_intermediate_inputs("generate")

    clear_directory_contents(config.generated_ct_dir)

    vae_model = load_vae_model(config, device)
    rflow_model = load_rflow_model(config, device)

    scheduler = RFlowScheduler(**config.scheduler_config)
    scheduler.set_timesteps(
        config.steps,
        input_img_size_numel=config.scheduler_config["base_img_size_numel"],
    )

    dataset = PatientConditionDataset(config.latent_ct_dir)

    loader = ThreadDataLoader(
        dataset=cast(MonaiDataset, dataset),
        batch_size=1,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    class_labels = torch.tensor([2], dtype=torch.long, device=device)
    spacing_tensor = torch.tensor(
        [[*config.spacing]],
        dtype=torch.float32,
        device=device,
    )

    vae_model.eval()
    rflow_model.eval()

    with torch.no_grad():
        for condition_latent, condition_path in tqdm(
            loader,
            desc="Generating CT variants",
        ):
            condition_latent = condition_latent.to(device, non_blocking=True) * config.latent_scale

            filename = os.path.basename(condition_path[0])

            if "_fraction_" not in filename:
                raise ValueError(f"Cannot extract patient ID from filename: {filename}")

            patient_id = filename.split("_fraction_")[0]
            patient_dir = config.generated_ct_dir / patient_id
            patient_dir.mkdir(parents=True, exist_ok=True)

            for variant_idx in range(1, config.cts_per_patient + 1):
                z_t = torch.randn_like(condition_latent).to(device)

                for timestep in scheduler.timesteps:
                    timestep_tensor = torch.tensor([timestep], device=device)

                    model_input = torch.cat(
                        [z_t, condition_latent],
                        dim=1,
                    )

                    velocity_pred = rflow_model(
                        model_input,
                        timestep_tensor,
                        class_labels=class_labels,
                        spacing_tensor=spacing_tensor,
                    )

                    z_t, _ = scheduler.step(
                        velocity_pred,
                        timestep,
                        z_t,
                    )

                reconstructed_ct = decode_latent_to_ct(
                    z_t=z_t / config.latent_scale,
                    vae_model=vae_model,
                    config=config,
                )

                save_path = patient_dir / f"{patient_id}_gen_{variant_idx}.pt"
                save_pt(reconstructed_ct[0, ...], save_path)

    del loader, rflow_model, scheduler, vae_model
    del class_labels, condition_latent, reconstructed_ct, spacing_tensor, z_t
    clean_pipeline_memory()


def load_pca_model_directory(
    pca_model_dir: Path,
    device: torch.device,
    expected_volume_shape: tuple[int, int, int],
) -> dict[str, Any]:
    """
    Load a fitted PCA model saved by `save_pca_model_directory` and validate tensor shapes.

    Components are pre-allocated on CPU without `torch.stack` to avoid CUDA OOM
    on large 3D DVF volumes.

    Parameters
    ----------
    pca_model_dir : Path
        Directory containing `meta_and_mean.pt` and `components/component_XXX.pt`.

    device : torch.device
        Target PyTorch device for `mean` and `explained_variance`.

    expected_volume_shape : tuple[int, int, int]
        Expected 3D spatial shape `(W, H, D)` (e.g. `config.target_image_size`).
        Verifies that `meta["spatial_shape"][1:]` matches it.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - `"mean"`: tensor of shape `(3, W, H, D)` on `device`
        - `"components"`: tensor of shape `(n_components, 3, W, H, D)` on CPU
        - `"explained_variance"`: tensor of shape `(n_components,)` on `device`
        - `"n_components"`: int

    Raises
    ------
    FileNotFoundError
        If `pca_model_dir`, `meta_and_mean.pt`, `components/`, or any component file is missing.

    KeyError
        If required keys are missing from `meta_and_mean.pt`.

    TypeError
        If loaded entries are not tensors of the expected type.

    ValueError
        If `n_components`, `spatial_shape`, `expected_volume_shape`, `mean`,
        `explained_variance`, or any component tensor has an invalid or mismatched
        shape or value.
    """

    if not pca_model_dir.exists():
        raise FileNotFoundError(f"PCA model directory does not exist: {pca_model_dir}")

    meta_path = pca_model_dir / "meta_and_mean.pt"
    if not meta_path.exists():
        raise FileNotFoundError(f"PCA metadata file does not exist: {meta_path}")

    meta = torch.load(meta_path, map_location="cpu", weights_only=False)

    required_keys = {"mean", "explained_variance", "spatial_shape", "n_components"}
    missing_keys = required_keys - meta.keys()
    if missing_keys:
        raise KeyError(f"Missing keys in {meta_path}: {sorted(missing_keys)}")

    n_components = int(meta["n_components"])
    if n_components < 1:
        raise ValueError(f"`n_components` must be at least 1, got {n_components}")

    spatial_shape = tuple(int(dim) for dim in meta["spatial_shape"])
    if len(spatial_shape) != 4 or spatial_shape[0] != 3 or any(dim <= 0 for dim in spatial_shape):
        raise ValueError(f"Expected `spatial_shape` of (3, W, H, D) with positive dims, got {spatial_shape}")

    expected_shape = tuple(int(dim) for dim in expected_volume_shape)
    if len(expected_shape) != 3 or any(dim <= 0 for dim in expected_shape):
        raise ValueError(
            f"Expected `expected_volume_shape` of (W, H, D) with positive dims, got {expected_volume_shape}"
        )
    if spatial_shape[1:] != expected_shape:
        raise ValueError(f"PCA volume shape {spatial_shape[1:]} does not match expected shape {expected_shape}")

    mean = meta["mean"]
    if tuple(mean.shape) != spatial_shape:
        raise ValueError(f"Expected `mean` shape {spatial_shape}, got {tuple(mean.shape)}")

    explained_variance = meta["explained_variance"]
    if tuple(explained_variance.shape) != (n_components,):
        raise ValueError(
            f"Expected `explained_variance` shape {(n_components,)}, got {tuple(explained_variance.shape)}"
        )
    if torch.any(explained_variance < 0):
        raise ValueError("`explained_variance` must be non-negative")

    comp_dir = pca_model_dir / "components"
    if not comp_dir.is_dir():
        raise FileNotFoundError(f"PCA components directory does not exist: {comp_dir}")

    # Pre-allocate once on CPU to avoid doubling memory via list + torch.stack
    components = torch.empty((n_components, *spatial_shape), dtype=torch.float32, device=device)
    for idx in range(n_components):
        comp_path = comp_dir / f"component_{idx:03d}.pt"
        if not comp_path.exists():
            raise FileNotFoundError(f"PCA component file does not exist: {comp_path}")

        comp = torch.load(comp_path, map_location="cpu", weights_only=False)
        if tuple(comp.shape) != spatial_shape:
            raise ValueError(f"Expected component {idx} ({comp_path}) shape {spatial_shape}, got {tuple(comp.shape)}")

        components[idx].copy_(comp.float())
        del comp

    return {
        "mean": mean.to(device).float(),
        "components": components,
        "explained_variance": explained_variance.to(device).float(),
        "n_components": n_components,
    }


def generate_pca_cts(config: MaisiTestingConfig) -> None:
    """
    Generate CT variants by sampling DVFs from the Atlas-space PCA model
    and warping each patient's planning CT.

    This function:
    - clears `config.generated_ct_dir`
    - loads the PCA model from `config.pca_model_dir`
    - loads Planning-to-Atlas DVFs from `config.atlas_dvf_dir` and matching
      processed planning CTs from `config.processed_ct_dir`
    - samples all PCA components from `N(0, 1)` to form an Atlas-space DVF
    - transports the sampled DVF back to planning space using the Planning-to-Atlas DVF
    - inverts the planning-space DVF and applies it to the planning CT
    - clamps, rounds, casts to int, and saves to `config.generated_ct_dir`

    Parameters
    ----------
    config : MaisiTestingConfig
        Pipeline configuration containing `pca_model_dir`, `atlas_dvf_dir`,
        `processed_ct_dir`, `generated_ct_dir`, `spacing`, `cts_per_patient`,
        `data_min`, and `data_max`.

    Raises
    ------
    FileNotFoundError
        If PCA files, DVF files, or matching planning CTs are missing.

    ValueError
        If filenames do not follow the expected `_fraction_` convention.
    """

    device = torch.device(config.device)

    if not config.processed_ct_dir.exists():
        raise FileNotFoundError(f"Processed CT directory does not exist: {config.processed_ct_dir}")

    config.generated_ct_dir.mkdir(parents=True, exist_ok=True)
    clear_directory_contents(config.generated_ct_dir)

    pca_model = load_pca_model_directory(
        config.pca_model_dir, device=device, expected_volume_shape=config.target_image_size
    )
    pca_mean: torch.Tensor = pca_model["mean"]
    pca_components: torch.Tensor = pca_model["components"]
    explained_variance: torch.Tensor = pca_model["explained_variance"]
    n_components: int = pca_model["n_components"]

    explained_std = torch.sqrt(explained_variance)

    dataset = PatientConditionDataset(config.atlas_dvf_dir)
    loader = ThreadDataLoader(
        dataset=cast(MonaiDataset, dataset),
        batch_size=1,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    with torch.no_grad():
        for dvf_to_atlas, dvf_path in tqdm(loader, desc="Generating PCA CT variants"):
            filename = os.path.basename(dvf_path[0])

            if "_fraction_" not in filename:
                raise ValueError(f"Cannot extract patient ID from filename: {filename}")

            planning_ct_path = config.processed_ct_dir / filename
            if not planning_ct_path.exists():
                raise FileNotFoundError(f"Matching planning CT does not exist: {planning_ct_path}")

            planning_ct = load_tensor(planning_ct_path)
            while planning_ct.ndim > 3 and planning_ct.shape[0] == 1:
                planning_ct = planning_ct.squeeze(0)
            if planning_ct.ndim != 3:
                raise ValueError(f"Expected 3D planning CT, got shape {tuple(planning_ct.shape)}")
            planning_ct = planning_ct.unsqueeze(0).to(device, non_blocking=True).float()

            dvf_to_atlas_3d = dvf_to_atlas[0].to(device, non_blocking=True).float()

            patient_id = filename.split("_fraction_")[0]
            patient_dir = config.generated_ct_dir / patient_id
            patient_dir.mkdir(parents=True, exist_ok=True)

            for variant_idx in range(1, config.cts_per_patient + 1):
                z = torch.randn(n_components, device=device, dtype=torch.float32)
                dvf_atlas = pca_mean + torch.einsum(
                    "k,kcdhw->cdhw",
                    z * explained_std,
                    pca_components,
                )

                dvf_planning = warp_field_with_dvf(
                    field=dvf_atlas,
                    dvf=dvf_to_atlas_3d,
                    voxel_spacing=config.spacing,
                )

                dvf_pullback = invert_dvf(dvf_planning, spacing=config.spacing)

                warped_ct = warp_field_with_dvf(
                    field=planning_ct,
                    dvf=dvf_pullback,
                    voxel_spacing=config.spacing,
                )

                generated_ct = postprocess_ct(warped_ct, config)

                save_path = patient_dir / f"{patient_id}_gen_{variant_idx}.pt"
                save_pt(generated_ct, save_path)

    del loader, pca_model, pca_mean, pca_components, explained_variance
    clean_pipeline_memory()


def run_generation(config: MaisiTestingConfig) -> None:
    """
    Generate CT variants according to `config.model_type`.

    Dispatches to:
    - `generate_ct_variants(config)` when `config.model_type` is `"diffusion"` or `"maisi"`
    - `generate_pca_cts(config)` when `config.model_type` is `"pca"`

    Parameters
    ----------
    config : MaisiTestingConfig
        Testing configuration object specifying `model_type` and pipeline paths.

    Raises
    ------
    ValueError
        If `config.model_type` is not a supported generation mode.
    """

    match config.model_type:
        case "image_flow":
            generate_image_flow_cts(config)
        case "pca":
            generate_pca_cts(config)
        case _:
            raise ValueError(f"Unsupported `config.model_type`: {config.model_type}. Expected 'image_flow', or 'pca'.")
