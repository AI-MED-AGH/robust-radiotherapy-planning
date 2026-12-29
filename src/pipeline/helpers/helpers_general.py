"""Shared utilities for pipeline execution, paths, and tensor loading."""

import gc
import shutil
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar, cast

import torch
from tqdm import tqdm

from src.pipeline.config import TestingConfig

_Task = TypeVar("_Task")
_Result = TypeVar("_Result")


def run_evaluation_tasks(  # noqa: UP047
    tasks: Sequence[_Task],
    prepare: Callable[[_Task], _Result],
    calculate_metrics: Callable[[_Task, _Result], None],
    device: str,
    description: str,
) -> None:
    """
    Prepare evaluation data ahead of metrics using a single CPU worker.

    Parameters
    ----------
    tasks : Sequence[_Task]
        Ordered tasks, including tasks belonging to different patients.

    prepare : Callable[[_Task], _Result]
        Load CPU inputs and prepare registration for one task. On CUDA, only
        the single worker calls this function, so it owns preparation caches.
        Return any patient context needed by the metric callback with the result.

    calculate_metrics : Callable[[_Task, _Result], None]
        Calculate metrics in the caller's thread using the prepared result.
        Must not mutate preparation caches while the worker is using them.

    device : str
        Metric device. CUDA with multiple tasks overlaps preparation of the
        next task with current metrics; CPU and single-task runs are sequential.

    description : str
        Progress-bar description.

    Notes
    -----
    Results are consumed in input order with at most one task prefetched.
    The current result is released after metric calculation. Exceptions from
    preparation or metric calculation propagate, and the executor waits for
    any active preparation before exiting.

    """
    with tqdm(tasks, desc=description) as progress:
        if torch.device(device).type == "cuda" and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="evaluation-registration") as executor:
                next_future = executor.submit(prepare, tasks[0])
                for index, task in enumerate(progress):
                    result = next_future.result()
                    if index + 1 < len(tasks):
                        next_future = executor.submit(prepare, tasks[index + 1])
                    calculate_metrics(task, result)
                    del result
        else:
            for task in progress:
                result = prepare(task)
                calculate_metrics(task, result)
                del result


def clean_pipeline_memory() -> None:
    """
    Release Python garbage and cached CUDA memory between heavy pipeline stages.

    This helper is intended for use after memory-intensive pipeline stages,
    such as latent encoding, CT generation, and metric calculation. It first
    asks Python to collect unreachable objects, then releases cached CUDA
    allocator blocks back to PyTorch so later stages can reuse GPU memory.

    The CUDA cache call is safe to execute even when CUDA is unavailable.

    """
    gc.collect()
    torch.cuda.empty_cache()


def is_planning_ct_path(path: str | Path) -> bool:
    """
    Determine whether a CT path identifies the planning scan.

    A planning CT is identified by the `"fraction_1_"` marker in its
    filename.

    Parameters
    ----------
    path : str | Path
        Path to a CT image.

    Returns
    -------
    bool
        `True` when the filename denotes a planning CT; otherwise, `False`.

    """
    return "fraction_1_" in Path(path).name


def extract_all_ct_paths(data_path_list: list[str] | list[dict[str, Any]]) -> list[str]:
    """
    Extract all unique CT paths from the evaluation data list.

    Assumptions:
    - The data list may contain either raw path strings or dictionaries.
    - If dictionaries are used, CT paths are read from "moving_image" and
      "fixed_image" when present.

    Parameters
    ----------
    data_path_list : list[str] | list[dict[str, Any]]
        List of CT paths or dictionaries describing CT pairs.

    Returns
    -------
    ct_paths : list[str]
        List of unique paths pointing to CT images.

    Raises
    ------
    ValueError
        If an item in the data list has an unsupported format.

    """
    ct_paths: list[str] = []
    seen_paths: set[str] = set()

    for item in data_path_list:
        if isinstance(item, str):
            item_paths = [item]

        elif isinstance(item, dict):
            item_paths = [cast(str, item[key]) for key in ("moving_image", "fixed_image") if key in item]
            if len(item_paths) == 0:
                raise ValueError(
                    "Expected dictionary item to contain at least one of 'moving_image' or 'fixed_image'. "
                    f"Got keys: {list(item.keys())}"
                )

        else:
            raise ValueError(f"Each test item must be either a string path or a dictionary. Got: {type(item)}")

        for path in item_paths:
            if path not in seen_paths:
                ct_paths.append(path)
                seen_paths.add(path)

    return ct_paths


def extract_patient_id(path: str | Path) -> str:
    """
    Extract patient ID from a CT tensor filename or generated output path.

    Supported filename patterns:
    - Planning CT / original CT:
        Patient_1_fraction_1_.pt -> Patient_1
    - Generated CT:
        Patient_1_gen_1.pt -> Patient_1

    If neither pattern is found, the parent folder name is returned as a
    fallback. This supports folder-based generated outputs such as:
        generated_ct/test/Patient_1/Patient_1_gen_1.pt

    Parameters
    ----------
    path : str | Path
        Path to a CT tensor file.

    Returns
    -------
    patient_id : str
        Extracted patient ID.

    Raises
    ------
    ValueError
        If `path` is empty.
        If patient ID cannot be extracted from the filename or parent folder.

    """
    path = Path(path)

    if str(path).strip() == "":
        raise ValueError("`path` cannot be empty")

    name = path.name

    if "_fraction_" in name:
        patient_id = name.split("_fraction_")[0]

    elif "_gen_" in name:
        patient_id = name.split("_gen_")[0]

    else:
        # fallback for folder-based generated outputs
        patient_id = path.parent.name

    if patient_id == "":
        raise ValueError(f"Could not extract patient ID from path: {path}")

    if patient_id in {".", ".."}:
        raise ValueError(f"Invalid patient ID extracted from path: {path}")

    return patient_id


def exclude_planning_cts(ct_groups: dict[str, list[Path]]) -> dict[str, list[Path]]:
    """
    Return CT groups with planning CT tensors removed.

    The returned dictionary preserves every patient key and the order of each
    patient's non-planning CT paths.

    Parameters
    ----------
    ct_groups : dict[str, list[Path]]
        CT tensor paths grouped by patient identifier.

    Returns
    -------
    dict[str, list[Path]]
        New patient groups containing only non-planning CT tensor paths.

    """
    return {
        patient_id: [path for path in paths if not is_planning_ct_path(path)] for patient_id, paths in ct_groups.items()
    }


def parse_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """
    Normalize the shape of a given Tensor.

    This helper parses tensors used by different stages of the testing
    pipeline to a unified shape.

    Shape handling:
    - If the tensor has 5 dimensions, the first dimension is treated as a
      batch dimension and removed.
    - If the tensor has 4 dimensions, the first dimension is treated as a
      channel dimension and removed.
    - The returned tensor is always converted to float and moved to CPU.

    Parameters
    ----------
    tensor : torch.Tensor
        The torch.Tensor to parse.

    Returns
    -------
    tensor : torch.Tensor
        Parsed tensor as a CPU float tensor, usually with shape:
        (X, Y, Z) or equivalent spatial dimensions.

    """
    # Remove batch dimension if present
    if tensor.ndim == 5:
        tensor = tensor[0]

    # Remove channel dimension if present
    if tensor.ndim == 4:
        tensor = tensor[0]

    return tensor


def load_tensor(path: str | Path) -> torch.Tensor:
    """
    Load a tensor from a `.pt` file and normalize its shape.

    This helper loads tensors saved by different stages of the testing
    pipeline. It supports files that contain either a raw tensor or a
    dictionary with an `"image"` key.

    Shape handling:
    - If the tensor has 5 dimensions, the first dimension is treated as a
      batch dimension and removed.
    - If the tensor has 4 dimensions, the first dimension is treated as a
      channel dimension and removed.
    - The returned tensor is always converted to float and moved to CPU.

    Parameters
    ----------
    path : str | Path
        Path to the `.pt` tensor file.

    Returns
    -------
    tensor : torch.Tensor
        Loaded tensor as a CPU float tensor, usually with shape:
        (X, Y, Z) or equivalent spatial dimensions.

    Raises
    ------
    ValueError
        If the loaded object is a dictionary but does not contain an `"image"`
        key.

    """
    loaded = cast(torch.Tensor | dict[str, torch.Tensor], torch.load(path, map_location="cpu", weights_only=True))

    if isinstance(loaded, dict):
        if "image" in loaded:
            tensor = loaded["image"]
        else:
            raise ValueError(f"Unsupported tensor dictionary keys: {loaded.keys()}")
    else:
        tensor = loaded

    tensor = tensor.float()

    return parse_tensor(tensor)


def _to_tensor_hu(
    tensor: torch.Tensor,
    data_min: float,
    data_max: float,
    device: torch.device | str,
    *,
    normalized: bool,
) -> torch.Tensor:
    """
    Convert a CT tensor to rounded HU values on a target device.

    This helper supports tensors already in HU-like units as well as tensors
    normalized to [0, 1]. Normalized tensors are linearly rescaled to
    [`data_min`, `data_max`].

    Parameters
    ----------
    tensor : torch.Tensor
        Input CT tensor.

    data_min : float
        Minimum HU value represented by normalized input tensors.

    data_max : float
        Maximum HU value represented by normalized input tensors.

    device : torch.device | str
        Device where the returned tensor should live.

    normalized : bool
        Whether the input CT values are normalized to [0, 1] instead of HU.

    Returns
    -------
    torch.Tensor
        Float tensor of rounded HU values on `device`.

    Raises
    ------
    ValueError
        If the tensor is empty, contains non-finite values, or `data_min` is
        greater than or equal to `data_max`.

    """
    if tensor.numel() == 0:
        raise ValueError("`tensor` cannot be empty")

    tensor = tensor.detach().float().to(device)

    if not torch.isfinite(tensor).all():
        raise ValueError("`tensor` contains NaN or infinite values")

    if data_min >= data_max:
        raise ValueError(f"`data_min` must be smaller than `data_max`. Got data_min={data_min}, data_max={data_max}")

    if not normalized:
        return tensor.round()

    return ((data_max - data_min) * tensor + data_min).round()


def load_hu_tensor(
    path: Path,
    config: TestingConfig,
    device: torch.device,
    *,
    normalized: bool,
) -> torch.Tensor:
    """
    Load one CT tensor file and convert it to HU values on a target device.

    Parameters
    ----------
    path : Path
        Path to the saved CT tensor.

    config : TestingConfig
        Pipeline configuration containing CT intensity range settings.

    device : torch.device
        Device where the returned tensor should be cached.

    normalized : bool
        Whether the input CT values are normalized to [0, 1] instead of HU.

    Returns
    -------
    torch.Tensor
        CT tensor in rounded HU values on `device`.

    """
    return _to_tensor_hu(
        load_tensor(path),
        data_min=config.data_min,
        data_max=config.data_max,
        device=device,
        normalized=normalized,
    )


def clear_directory_contents(directory: Path) -> None:
    """
    Delete every item inside an output directory while preserving the directory.

    Pipeline stages use this helper at the beginning of their public entry
    points so repeated runs do not mix new outputs with leftovers from earlier
    runs. The directory itself is retained because downstream code writes to
    the configured path directly.

    Symbolic links are treated as files and unlinked rather than traversed.
    Real subdirectories are removed recursively.

    Parameters
    ----------
    directory : Path
        Directory whose contents should be removed. The path is created if it
        does not already exist.

    Raises
    ------
    OSError
        If the directory cannot be created, or if one of its contents cannot be
        removed because of permissions, locks, or another filesystem error.

    """
    directory.mkdir(parents=True, exist_ok=True)

    for item in directory.iterdir():
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(item)
        else:
            item.unlink()
