"""Encode processed CTs and atlas displacement fields for inference."""

import glob
import os
from pathlib import Path

import torch
from monai.apps.generation.maisi.networks.autoencoderkl_maisi import (
    AutoencoderKlMaisi,
)
from monai.data import Dataset, ThreadDataLoader  # type: ignore[attr-defined]
from monai.transforms import Compose, EnsureTyped  # type: ignore[attr-defined]
from tqdm import tqdm

from src.data_utils import LoadProcessedTensord, sliding_window_inference
from src.pca_registration import compute_bspline_dvf
from src.pipeline.config import TestingConfig
from src.pipeline.helpers.helpers_general import (
    clean_pipeline_memory,
    clear_directory_contents,
    load_tensor,
    parse_tensor,
)
from src.tensor_io import save_pt


def build_processed_ct_loader(
    config: TestingConfig,
    save_dir: Path | None = None,
    batch_size: int = 1,
) -> ThreadDataLoader:
    """
    Build a dataloader for processed planning CT tensors.

    This function scans `config.processed_ct_dir` for planning CT `.pt` files
    and creates a MONAI dataloader that loads them for encoding.

    Each sample has the format:
        {
            "image": path_to_processed_ct_tensor,
            "save_path": path_to_output_encoded_tensor,
        }

    Assumptions:
    - Processed CTs are stored in `config.processed_ct_dir`.
    - Planning CTs are identified by "fraction_1_" in the filename.
    - Processed CTs are saved as `.pt` files.
    - The filename is preserved when saving output tensors into `save_dir`.

    Parameters
    ----------
    config : TestingConfig
        Configuration object containing input/output directories.

    save_dir : Path | None, default=None
        Directory where encoded outputs will be saved. Defaults to `config.latent_ct_dir`.

    batch_size : int, default=1
        Batch size used by the dataloader.
        For large 3D CT volumes, this is usually 1.

    Returns
    -------
    loader : ThreadDataLoader
        MONAI dataloader over processed planning CT tensors.

    Raises
    ------
    FileNotFoundError
        If `config.processed_ct_dir` does not exist.

    ValueError
        If no planning CT `.pt` files are found or batch size is invalid.

    """
    if batch_size < 1:
        raise ValueError("`batch_size` must be at least 1")

    if not config.processed_ct_dir.exists():
        raise FileNotFoundError(f"Processed CT directory does not exist: {config.processed_ct_dir}")

    target_dir = config.latent_ct_dir if save_dir is None else save_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    transform = Compose(
        [
            LoadProcessedTensord(keys=["image"]),
            EnsureTyped(keys=["image"], track_meta=False),
        ]
    )

    test_files = []

    for file_path in sorted(glob.glob(str(config.processed_ct_dir / "*.pt"))):
        filename = os.path.basename(file_path)

        if "fraction_1_" not in filename:
            continue

        test_files.append(
            {
                "image": file_path,
                "save_path": str(target_dir / filename),
            }
        )

    if len(test_files) == 0:
        raise ValueError(
            f"No processed planning CT `.pt` files found in: {config.processed_ct_dir}. "
            "Run `prepare_test_data(config)` first"
        )

    dataset = Dataset(data=test_files, transform=transform)

    return ThreadDataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=config.device == "cuda",
    )


def load_vae_model(
    config: TestingConfig,
    device: torch.device,
) -> AutoencoderKlMaisi:
    """
    Initialize the MAISI VAE model and load pretrained weights.

    Assumptions:
    - `config.vae_config` matches the architecture used to train the weights.
    - `config.vae_weight_path` points to a valid MAISI VAE checkpoint.
    - The checkpoint is compatible with `AutoencoderKlMaisi`.

    Parameters
    ----------
    config : TestingConfig
        Configuration object containing VAE architecture and weight path.

    device : torch.device
        Device on which the model should be loaded.

    Returns
    -------
    vae_model : AutoencoderKlMaisi
        Initialized VAE model in evaluation mode.

    Raises
    ------
    FileNotFoundError
        If the VAE weight file does not exist.

    RuntimeError
        If the checkpoint cannot be loaded into the VAE model.
        This usually means that `config.vae_config` does not match the
        checkpoint architecture.

    """
    if config.vae_config is None:
        raise ValueError("`config.vae_config` is None. The VAE configuration must be set before loading the model")

    if not config.vae_weight_path.exists():
        raise FileNotFoundError(f"VAE weight file does not exist: {config.vae_weight_path}")

    vae_model = AutoencoderKlMaisi(**config.vae_config).to(device)

    state_dict = torch.load(
        config.vae_weight_path,
        map_location=device,
        weights_only=True,
    )

    vae_model.load_state_dict(state_dict)
    vae_model.eval()

    return vae_model


def encode_latents(config: TestingConfig) -> None:
    """
    Encode processed planning CTs into latent representations using MAISI VAE.

    This function:
    - clears `config.latent_ct_dir`
    - loads the pretrained MAISI VAE
    - loads processed planning CT tensors from `config.processed_ct_dir`
    - applies sliding-window VAE encoding
    - saves latent tensors to `config.latent_ct_dir`

    Assumptions:
    - `prepare_test_data(config)` has already been run.
    - Processed CTs are available as `.pt` files.
    - The VAE checkpoint is available at `config.vae_weight_path`.
    - The VAE config matches the checkpoint architecture.
    - The encoder output is deterministic by using the latent mean `mu`,
      not a randomly sampled latent.

    Parameters
    ----------
    config : TestingConfig
        Configuration object containing model paths, output paths, and
        inference settings.

    Raises
    ------
    FileNotFoundError
        If processed planning CTs or VAE weights are missing.

    ValueError
        If no processed planning CTs are found or config values are invalid.

    RuntimeError
        If the VAE checkpoint is incompatible with the VAE config.

    OSError
        If the latent CT output directory cannot be cleared.

    """
    device = torch.device(config.device)

    config.validate_intermediate_inputs("encode")

    clear_directory_contents(config.latent_ct_dir)

    vae_model = load_vae_model(
        config=config,
        device=device,
    )

    loader = build_processed_ct_loader(
        config=config,
    )

    def vae_encoder_wrapper(image_patch: torch.Tensor) -> torch.Tensor:
        """
        Encode an image patch into latent space using the VAE encoder.

        The MAISI VAE encoder returns distribution parameters. For testing,
        the mean is used instead of sampling to keep encoding deterministic.

        Parameters
        ----------
        image_patch : torch.Tensor
            Input CT image patch.

        Returns
        -------
        mu : torch.Tensor
            Mean latent representation of the image patch.

        """
        mu, _ = vae_model.encode(image_patch)
        return mu

    with torch.no_grad():
        for batch in tqdm(loader, desc="Encoding planning CTs"):
            encoded_ct = sliding_window_inference(
                image=batch["image"].to(device, non_blocking=True),
                chunk_size=config.chunk_size_encoder,
                halo_size=config.halo_encoder,
                model=vae_encoder_wrapper,
                model_type="encoder",
                factor=config.encoder_decoder_factor,
            )

            save_path = Path(batch["save_path"][0])
            save_path.parent.mkdir(parents=True, exist_ok=True)

            save_pt(encoded_ct[0, ...], save_path)

    del encoded_ct, loader
    clean_pipeline_memory()


def load_atlas_ct(pca_model_dir: Path) -> torch.Tensor:
    """
    Load the 3D Atlas CT volume from the PCA model directory.

    Assumptions:
    - `pca_model_dir` contains `atlas.pt`.

    Parameters
    ----------
    pca_model_dir : Path
        Directory containing the PCA model and `atlas.pt`.

    Returns
    -------
    torch.Tensor
        3D Atlas CT tensor of shape `(W, H, D)` on CPU.

    Raises
    ------
    FileNotFoundError
        If `pca_model_dir` or `atlas.pt` does not exist.

    TypeError
        If the loaded object is not a `torch.Tensor`.

    """
    if not pca_model_dir.exists():
        raise FileNotFoundError(f"PCA model directory does not exist: {pca_model_dir}")

    atlas_ct_path = pca_model_dir / "atlas.pt"
    if not atlas_ct_path.exists():
        raise FileNotFoundError(f"Atlas CT file does not exist: {atlas_ct_path}")

    return load_tensor(atlas_ct_path)


def encode_atlas_dvf(config: TestingConfig) -> None:
    """
    Fit B-spline DVFs between the Atlas CT and processed planning CTs.

    This function:
    - clears `config.atlas_dvf_dir`
    - loads `atlas.pt` from `config.pca_model_dir`
    - loads processed planning CT tensors from `config.processed_ct_dir`
    - fits a B-spline DVF mapping planning CT space to Atlas CT space
      (fixed=planning CT, moving=atlas CT) so sampled Atlas DVFs can be
      warped back into patient planning space via `grid_sample`
    - saves DVF tensors of shape `(3, W, H, D)` to `config.atlas_dvf_dir`

    Parameters
    ----------
    config : TestingConfig
        Configuration object containing processed CT paths, `pca_model_dir`,
        `atlas_dvf_dir`, and `spacing`.

    Raises
    ------
    FileNotFoundError
        If processed planning CTs, `pca_model_dir`, or `atlas.pt` are missing.

    ValueError
        If no processed planning CTs are found or volume shapes mismatch.

    OSError
        If `config.atlas_dvf_dir` cannot be cleared.

    """
    config.atlas_dvf_dir.mkdir(parents=True, exist_ok=True)
    clear_directory_contents(config.atlas_dvf_dir)

    atlas_ct = load_atlas_ct(config.pca_model_dir)

    loader = build_processed_ct_loader(
        config=config,
        save_dir=config.atlas_dvf_dir,
    )

    for batch in tqdm(loader, desc="Fitting Atlas-to-Planning DVFs"):
        planning_ct = parse_tensor(batch["image"])

        dvf = compute_bspline_dvf(
            fixed_tensor=planning_ct,
            moving_tensor=atlas_ct,
            spacing=config.spacing,
        )

        save_path = Path(batch["save_path"][0])
        save_path.parent.mkdir(parents=True, exist_ok=True)

        save_pt(dvf, save_path)

    del atlas_ct, loader
    clean_pipeline_memory()


def encode_data(config: TestingConfig) -> None:
    """
    Encode processed planning CTs according to `config.model_type`.

    Dispatches to:
    - `encode_latents(config)` when `config.model_type` is `"image_flow"`
    - `encode_atlas_dvf(config)` when `config.model_type` is `"pca"`

    Parameters
    ----------
    config : TestingConfig
        Testing configuration object specifying `model_type` and pipeline paths.

    Raises
    ------
    ValueError
        If `config.model_type` is not a supported encoding mode.

    """
    match config.model_type:
        case "image_flow":
            encode_latents(config)
        case "pca":
            encode_atlas_dvf(config)
        case _:
            raise ValueError(f"Unsupported `config.model_type`: {config.model_type}. Expected 'image_flow', or 'pca'.")
