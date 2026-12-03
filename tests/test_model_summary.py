import torch
from torch import nn

from src.utils.model_summary import format_model_summary, summarize_model


def test_model_summary_separates_trainable_and_frozen_parameters() -> None:
    model = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1))
    model[1].weight.requires_grad_(False)
    model[1].bias.requires_grad_(False)

    summary = summarize_model(model)

    assert summary.trainable_params == 9
    assert summary.non_trainable_params == 4
    assert summary.total_params == 13
    assert "Trainable params: 9" in format_model_summary(model)
    assert "Non-trainable params: 4" in format_model_summary(model)
