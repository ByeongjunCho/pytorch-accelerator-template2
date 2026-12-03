import torch


def adamw(parameters, **params) -> torch.optim.Optimizer:
    return torch.optim.AdamW(parameters, **params)


def cosine_annealing(optimizer: torch.optim.Optimizer, **params):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **params)
