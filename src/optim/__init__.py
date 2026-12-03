from .torch_optim import adamw, cosine_annealing

OPTIMIZERS = {"adamw": adamw}
SCHEDULERS = {"cosine_annealing": cosine_annealing}


def create_optimizer(name: str, parameters, **params):
    try:
        return OPTIMIZERS[name](parameters, **params)
    except KeyError as error:
        raise ValueError(f"Unknown optimizer '{name}'. Available: {sorted(OPTIMIZERS)}") from error


def create_scheduler(name: str, optimizer, **params):
    try:
        return SCHEDULERS[name](optimizer, **params)
    except KeyError as error:
        raise ValueError(f"Unknown scheduler '{name}'. Available: {sorted(SCHEDULERS)}") from error


__all__ = ["OPTIMIZERS", "SCHEDULERS", "create_optimizer", "create_scheduler"]
