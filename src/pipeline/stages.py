"""Stage names and stage groups for the test pipeline."""

from typing import Literal, get_args

PipelineStage = Literal["prepare", "encode", "generate", "evaluate", "dose-generate", "dose-evaluate", "all"]

PIPELINE_STAGES: tuple[str, ...] = get_args(PipelineStage)
