"""Save PyTorch tensors and checkpoints through a shared serialization helper."""

import copy
from pathlib import Path
from typing import Any

import torch


def _snapshot(
    value: torch.Tensor | dict[str, Any] | list[Any] | tuple[Any, ...],
) -> torch.Tensor | dict[str, Any] | list[Any] | tuple[Any, ...]:
    """
    Recursively copy tensors to independent CPU storage.

    Parameters
    ----------
    value : torch.Tensor | dict[str, Any] | list[Any] | tuple[Any]
        A tensor or checkpoint. Traversal follows dictionary values,
        list elements, and tuple elements.

    Returns
    -------
    torch.Tensor | dict[str, Any] | list[Any] | tuple[Any]
        A snapshot with each tensor replaced by its detached CPU clone.
        Dictionaries retain their keys and shallow-copied attributes, including
        model state dictionary metadata. Lists and tuples are rebuilt, and
        other leaves are returned by reference.

    """
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()

    if isinstance(value, dict):
        # Keep state_dict attributes, including module version metadata
        result = copy.copy(value)
        result.update((key, _snapshot(item)) for key, item in value.items())
        return result

    if isinstance(value, list):
        return [_snapshot(item) for item in value]

    if isinstance(value, tuple):
        return tuple(_snapshot(item) for item in value)

    return value


def save_pt(value: Any, destination: str | Path) -> None:
    """
    Write a tensor or checkpoint to a native archive readable by `torch.load`.

    Each tensor is saved with `detach().cpu().clone()`. Detaching removes its
    connection to the autograd graph and leaves its accumulated gradient behind.
    Moving to CPU makes the snapshot loadable on CPU-only machines. Cloning
    gives the snapshot independent storage even when the input is already on
    CPU or is a view into a larger tensor.

    Parameters
    ----------
    value : Any
        A tensor or checkpoint. Traversal follows dictionary values,
        list elements, and tuple elements.

    destination : str | Path
        Output file path (conventionally ending in `.pt`).
        For a path, the parent directory must already exist and and the existing file is overwritten.

    """
    snapshot = _snapshot(value)

    torch.save(snapshot, destination)
