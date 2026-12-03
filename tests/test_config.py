import pytest
from hydra.errors import ConfigCompositionException

from src.utils import load_config


def test_default_config_loads() -> None:
    config = load_config()
    assert config.checkpoint.monitor == "val/accuracy"
    assert config.data.name == "mnist"
    assert config.data.params["root"] == "./data"


def test_smoke_group_and_overrides_compose() -> None:
    config = load_config(
        overrides=[
            "experiment=smoke",
            "optimizer.params.lr=0.00003",
            "experiment_name=override-test",
            "logger.wandb.name=override-run",
            "paths.root_dir=/tmp/mnist-example",
        ],
    )
    assert config.trainer.limit_train_batches == 2
    assert config.trainer.cpu
    assert config.optimizer.params["lr"] == 0.00003
    assert config.experiment_name == "override-test"
    assert config.logger.wandb.name == "override-run"
    assert config.data.params["root"] == "/tmp/mnist-example/data"


def test_unknown_override_is_rejected() -> None:
    with pytest.raises(ConfigCompositionException, match="optimizer.params.unknown"):
        load_config(overrides=["optimizer.params.unknown=1"])


def test_invalid_composed_config_is_rejected() -> None:
    with pytest.raises(ValueError, match="limit_train_batches"):
        load_config(overrides=["trainer.limit_train_batches=0"])


def test_fp16_smoke_defines_positive_initial_scale() -> None:
    config = load_config(overrides=["experiment=whisper_fp16_smoke"])
    assert config.trainer.mixed_precision == "fp16"
    assert config.trainer.fp16_initial_scale == 8192.0
    with pytest.raises(ValueError, match="fp16_initial_scale"):
        load_config(overrides=["experiment=whisper_fp16_smoke", "trainer.fp16_initial_scale=0"])
