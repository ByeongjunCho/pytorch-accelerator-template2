from __future__ import annotations

from dataclasses import dataclass, field, fields
from math import isfinite
from typing import Any, TypeVar

from hydra import compose, initialize_config_module
from omegaconf import DictConfig, OmegaConf


@dataclass
class ComponentConfig:
    """A registry key and constructor arguments for a pluggable component."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class SchedulerConfig:
    enabled: bool = False
    name: str = "cosine_annealing"
    params: dict[str, Any] = field(default_factory=dict)
    interval: str = "epoch"


@dataclass
class GenerationConfig:
    every_n_epochs: int = 1
    batch_limit: int | float = -1
    max_new_tokens: int = 128
    num_beams: int = 1


@dataclass
class TrainerConfig:
    name: str = "classification"
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    max_epochs: int = 10
    mixed_precision: str = "no"
    fp16_initial_scale: float | None = None
    gradient_accumulation_steps: int = 1
    max_grad_norm: float | None = None
    deterministic: bool = False
    limit_train_batches: int | float = 1.0
    limit_val_batches: int | float = 1.0
    limit_test_batches: int | float = 1.0
    validate_every_n_epochs: int = 1
    log_every_n_steps: int = 50
    test_after_fit: bool = False
    cpu: bool = False


@dataclass
class CheckpointConfig:
    enabled: bool = True
    monitor: str = "val/accuracy"
    mode: str = "max"
    save_last: bool = True
    save_top_k: int = 1
    save_every_n_epochs: int | None = None


@dataclass
class EarlyStoppingConfig:
    enabled: bool = True
    monitor: str = "val/accuracy"
    mode: str = "max"
    patience: int = 5
    min_delta: float = 0.0


@dataclass
class CSVLoggerConfig:
    enabled: bool = True


@dataclass
class TensorBoardLoggerConfig:
    enabled: bool = True


@dataclass
class WandbLoggerConfig:
    enabled: bool = False
    project: str = "pytorch-accelerator-template"
    entity: str | None = None
    name: str | None = None
    group: str | None = None
    id: str | None = None
    resume: str | None = None
    mode: str = "online"


@dataclass
class LoggerConfig:
    csv: CSVLoggerConfig = field(default_factory=CSVLoggerConfig)
    tensorboard: TensorBoardLoggerConfig = field(default_factory=TensorBoardLoggerConfig)
    wandb: WandbLoggerConfig = field(default_factory=WandbLoggerConfig)


@dataclass
class ExperimentConfig:
    experiment_name: str = "mnist"
    seed: int = 42
    data: ComponentConfig = field(default_factory=lambda: ComponentConfig("mnist"))
    model: ComponentConfig = field(default_factory=lambda: ComponentConfig("mnist_cnn"))
    loss: ComponentConfig = field(default_factory=lambda: ComponentConfig("cross_entropy"))
    metrics: list[ComponentConfig] = field(default_factory=lambda: [ComponentConfig("accuracy")])
    optimizer: ComponentConfig = field(default_factory=lambda: ComponentConfig("adamw"))
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    logger: LoggerConfig = field(default_factory=LoggerConfig)


T = TypeVar("T")


def _build(cls: type[T], values: dict[str, Any] | None) -> T:
    values = values or {}
    known = {item.name for item in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown settings for {cls.__name__}: {sorted(unknown)}")
    return cls(**values)


def load_config(config_name: str = "train", overrides: list[str] | None = None) -> ExperimentConfig:
    """Compose a config without launching a Hydra job, for notebooks and tests."""
    with initialize_config_module(version_base="1.3", config_module="configs"):
        return experiment_config(compose(config_name=config_name, overrides=overrides))


def experiment_config(cfg: DictConfig) -> ExperimentConfig:
    resolved = OmegaConf.to_container(cfg, resolve=True)
    raw = {key: value for key, value in resolved.items() if key not in {"paths", "task_name", "ckpt_path"}}
    config = _build(ExperimentConfig, raw)
    config.data = _build(ComponentConfig, raw.get("data"))
    config.model = _build(ComponentConfig, raw.get("model"))
    config.loss = _build(ComponentConfig, raw.get("loss"))
    config.metrics = [_build(ComponentConfig, value) for value in raw.get("metrics", [])]
    config.optimizer = _build(ComponentConfig, raw.get("optimizer"))
    config.scheduler = _build(SchedulerConfig, raw.get("scheduler"))
    trainer = raw.get("trainer") or {}
    config.trainer = _build(TrainerConfig, trainer)
    config.trainer.generation = _build(GenerationConfig, trainer.get("generation"))
    config.checkpoint = _build(CheckpointConfig, raw.get("checkpoint"))
    config.early_stopping = _build(EarlyStoppingConfig, raw.get("early_stopping"))
    logger = raw.get("logger") or {}
    config.logger = LoggerConfig(
        csv=_build(CSVLoggerConfig, logger.get("csv")),
        tensorboard=_build(TensorBoardLoggerConfig, logger.get("tensorboard")),
        wandb=_build(WandbLoggerConfig, logger.get("wandb")),
    )
    validate_config(config)
    return config


def validate_config(config: ExperimentConfig) -> None:
    for label, component in (("data", config.data), ("model", config.model), ("loss", config.loss), ("optimizer", config.optimizer)):
        if not component.name or not isinstance(component.params, dict):
            raise ValueError(f"{label} requires a non-empty name and a params mapping.")
    if not config.metrics:
        raise ValueError("At least one metric must be configured.")
    if any(not metric.name or not isinstance(metric.params, dict) for metric in config.metrics):
        raise ValueError("Every metric requires a non-empty name and a params mapping.")
    if config.trainer.max_epochs < 1 or config.trainer.gradient_accumulation_steps < 1:
        raise ValueError("trainer.max_epochs and gradient_accumulation_steps must be >= 1.")
    if config.trainer.validate_every_n_epochs < 1 or config.trainer.log_every_n_steps < 1:
        raise ValueError("validation and logging intervals must be >= 1.")
    for field_name in ("limit_train_batches", "limit_val_batches", "limit_test_batches"):
        value = getattr(config.trainer, field_name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"trainer.{field_name} must be a positive integer or a fraction in (0, 1].")
        if isinstance(value, float) and value > 1:
            raise ValueError(f"trainer.{field_name} as a float must not exceed 1.")
    generation = config.trainer.generation
    limit = generation.batch_limit
    if not (
        type(limit) is int and limit >= -1
        or type(limit) is float and 0.0 <= limit <= 1.0
    ):
        raise ValueError("trainer.generation.batch_limit must be -1, a batch count, or a fraction in [0, 1].")
    if type(generation.every_n_epochs) is not int or generation.every_n_epochs < 0:
        raise ValueError("trainer.generation.every_n_epochs must be a nonnegative integer.")
    for value in (generation.max_new_tokens, generation.num_beams):
        if type(value) is not int or value < 1:
            raise ValueError("trainer.generation.max_new_tokens and num_beams must be positive integers.")
    if config.trainer.mixed_precision not in {"no", "fp16", "bf16"}:
        raise ValueError("trainer.mixed_precision must be one of: no, fp16, bf16.")
    scale = config.trainer.fp16_initial_scale
    if scale is not None and (
        config.trainer.mixed_precision != "fp16"
        or type(scale) not in {int, float} or not isfinite(scale) or scale <= 0
    ):
        raise ValueError("trainer.fp16_initial_scale requires fp16 and a positive finite value.")
    for name, callback in (("checkpoint", config.checkpoint), ("early_stopping", config.early_stopping)):
        if callback.mode not in {"min", "max"}:
            raise ValueError(f"{name}.mode must be 'min' or 'max'.")
    if config.checkpoint.save_top_k < 0:
        raise ValueError("checkpoint.save_top_k must be >= 0.")
    save_every = config.checkpoint.save_every_n_epochs
    if save_every is not None and (type(save_every) is not int or save_every < 1):
        raise ValueError("checkpoint.save_every_n_epochs must be a positive integer or null.")
    if config.logger.wandb.mode not in {"online", "offline", "disabled"}:
        raise ValueError("logger.wandb.mode must be online, offline, or disabled.")
    if config.logger.wandb.resume not in {None, "allow", "must", "never", "auto"}:
        raise ValueError("logger.wandb.resume must be null, allow, must, never, or auto.")
    if config.scheduler.interval not in {"epoch", "step"}:
        raise ValueError("scheduler.interval must be epoch or step.")
