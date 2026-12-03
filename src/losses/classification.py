from torch import nn


def cross_entropy(**params) -> nn.Module:
    return nn.CrossEntropyLoss(**params)
