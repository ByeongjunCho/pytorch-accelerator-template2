from .accuracy import accuracy

METRICS = {"accuracy": accuracy}


def create_metric(name: str, **params):
    try:
        return METRICS[name](**params)
    except KeyError as error:
        raise ValueError(f"Unknown metric '{name}'. Available: {sorted(METRICS)}") from error


__all__ = ["METRICS", "accuracy", "create_metric"]
