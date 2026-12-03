from __future__ import annotations

from dataclasses import dataclass

from torch import nn


@dataclass(frozen=True)
class ModelSummary:
    trainable_params: int
    non_trainable_params: int
    total_params: int
    parameter_size_mb: float


def summarize_model(model: nn.Module) -> ModelSummary:
    """Count model parameters and their current-dtype storage size."""
    trainable = 0
    frozen = 0
    parameter_bytes = 0
    for parameter in model.parameters():
        count = parameter.numel()
        parameter_bytes += count * parameter.element_size()
        if parameter.requires_grad:
            trainable += count
        else:
            frozen += count
    return ModelSummary(
        trainable_params=trainable,
        non_trainable_params=frozen,
        total_params=trainable + frozen,
        parameter_size_mb=parameter_bytes / 1_000_000,
    )


def _format_parameter_count(count: int) -> str:
    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.1f} B"
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f} M"
    if count >= 1_000:
        return f"{count / 1_000:.1f} K"
    return str(count)


def format_model_summary(model: nn.Module) -> str:
    summary = summarize_model(model)
    return "\n".join(
        (
            "[Model summary]",
            f"Model: {model.__class__.__name__}",
            f"Trainable params: {_format_parameter_count(summary.trainable_params)}",
            f"Non-trainable params: {_format_parameter_count(summary.non_trainable_params)}",
            f"Total params: {_format_parameter_count(summary.total_params)}",
            f"Total estimated model params size (MB): {summary.parameter_size_mb:,.3f}",
        )
    )
