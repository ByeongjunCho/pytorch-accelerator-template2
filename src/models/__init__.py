from .mnist_cnn import MNISTClassifier
from .whisper_large_v3_turbo import create_whisper_lora

MODELS = {"mnist_cnn": MNISTClassifier, "whisper_large_v3_turbo": create_whisper_lora}


def create_model(name: str, **params):
    try:
        return MODELS[name](**params)
    except KeyError as error:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(MODELS)}") from error


__all__ = ["MODELS", "MNISTClassifier", "create_model"]
