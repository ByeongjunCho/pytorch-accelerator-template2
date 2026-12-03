from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

import hydra
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import GradScalerKwargs
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from src.data import create_dataloaders
from src.engine import create_trainer
from src.loggers import CSVLogger, CompositeLogger, TensorBoardLogger, WandbLogger
from src.models import create_model
from src.optim import create_optimizer, create_scheduler
from src.utils import format_model_summary, seed_everything
from src.utils.config import experiment_config
from src.utils.distributed import main_process_first
from src.utils.hydra_run import configure_worker, run_directory, run_sweep_job_in_subprocess
from src.utils.provenance import record_data_manifest, record_environment

log = logging.getLogger(__name__)


def build_loggers(config, run_dir: Path, accelerator: Accelerator) -> CompositeLogger:
    if not accelerator.is_main_process:
        return CompositeLogger([])
    loggers = []
    if config.logger.csv.enabled:
        loggers.append(CSVLogger(run_dir / "metrics.csv"))
    if config.logger.tensorboard.enabled:
        loggers.append(TensorBoardLogger(run_dir / "tensorboard"))
    if config.logger.wandb.enabled:
        loggers.append(
            WandbLogger(
                project=config.logger.wandb.project,
                entity=config.logger.wandb.entity,
                name=config.logger.wandb.name,
                group=config.logger.wandb.group,
                run_id=config.logger.wandb.id,
                resume=config.logger.wandb.resume,
                mode=config.logger.wandb.mode,
                run_dir=run_dir,
                config=asdict(config),
            )
        )
    return CompositeLogger(loggers)


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    if run_sweep_job_in_subprocess("src.train"):
        return
    config = experiment_config(cfg)
    scale = config.trainer.fp16_initial_scale
    handlers = [GradScalerKwargs(init_scale=scale)] if scale is not None else []
    accelerator = Accelerator(
        cpu=config.trainer.cpu,
        mixed_precision=config.trainer.mixed_precision,
        gradient_accumulation_steps=config.trainer.gradient_accumulation_steps,
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=config.seed),
        kwargs_handlers=handlers,
    )
    seed_everything(config.seed, config.trainer.deterministic)
    run_dir = run_directory(accelerator)
    if accelerator.is_main_process:
        OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
        log.info("Run directory: %s", run_dir)

    with main_process_first(accelerator):
        train_loader, val_loader, test_loader = create_dataloaders(config.data.name, **config.data.params)
    model = create_model(config.model.name, **config.model.params)
    if accelerator.is_main_process:
        log.info("\n%s", format_model_summary(model))
    parameters = (parameter for parameter in model.parameters() if parameter.requires_grad)
    optimizer = create_optimizer(config.optimizer.name, parameters, **config.optimizer.params)
    collator = train_loader.collate_fn
    scheduler = (
        create_scheduler(config.scheduler.name, optimizer, **config.scheduler.params)
        if config.scheduler.enabled
        else None
    )
    val_loaders = val_loader if isinstance(val_loader, (list, tuple)) else (val_loader,)
    test_loaders = (test_loader,) if test_loader is not None else ()
    if len(val_loaders) > 1:
        for monitor in (config.checkpoint, config.early_stopping):
            if monitor.enabled and any(
                part.startswith("loader_") and part != "loader_1" for part in monitor.monitor.split("/")
            ):
                raise ValueError("Checkpoint selection and early stopping must use validation loader 1.")
        if accelerator.is_main_process:
            log.info("Validation loader 1 is primary for checkpoint selection and early stopping.")
    if accelerator.is_main_process:
        record_environment(run_dir, accelerator, model, config)
        record_data_manifest(run_dir, [
            ("train", train_loader),
            *((f"validation_{index}", loader) for index, loader in enumerate(val_loaders, 1)),
            *(("test", loader) for loader in test_loaders),
        ])
    model, optimizer, train_loader, *prepared_eval = accelerator.prepare(
        model, optimizer, train_loader, *val_loaders, *test_loaders,
    )
    val_loaders = prepared_eval[:len(val_loaders)]
    test_loader = prepared_eval[-1] if test_loaders else None
    trainer = create_trainer(
        collator=collator,
        accelerator=accelerator,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        logger=build_loggers(config, run_dir, accelerator),
        run_dir=run_dir,
        config=config,
    )
    try:
        if cfg.ckpt_path:
            trainer.resume(to_absolute_path(cfg.ckpt_path))
        trainer.fit(train_loader, val_loaders, test_loader)
    finally:
        trainer.logger.finish()


if __name__ == "__main__":
    configure_worker()
    main()
