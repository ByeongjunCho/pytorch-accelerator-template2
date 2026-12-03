from __future__ import annotations

import hydra
from accelerate import Accelerator
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from src.data import create_dataloaders
from src.engine import create_trainer
from src.models import create_model
from src.train import build_loggers
from src.utils import seed_everything
from src.utils.checkpoint import load_checkpoint
from src.utils.config import experiment_config
from src.utils.distributed import main_process_first
from src.utils.hydra_run import configure_worker, run_directory, run_sweep_job_in_subprocess
from src.utils.provenance import record_data_manifest, record_environment


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval")
def main(cfg: DictConfig) -> None:
    if run_sweep_job_in_subprocess("src.eval"):
        return
    checkpoint_path = to_absolute_path(cfg.ckpt_path)
    config = experiment_config(cfg)
    accelerator = Accelerator(cpu=config.trainer.cpu, mixed_precision=config.trainer.mixed_precision)
    seed_everything(config.seed, config.trainer.deterministic)
    run_dir = run_directory(accelerator)
    if accelerator.is_main_process:
        OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
    with main_process_first(accelerator):
        _, _, test_loader = create_dataloaders(config.data.name, **config.data.params)
    if test_loader is None:
        raise ValueError(f"Data module '{config.data.name}' does not provide a test loader.")

    model = create_model(config.model.name, **config.model.params)
    if accelerator.is_main_process:
        record_environment(run_dir, accelerator, model, config)
        record_data_manifest(run_dir, [("test", test_loader)])
    checkpoint = load_checkpoint(checkpoint_path, accelerator)
    collator = test_loader.collate_fn
    model, test_loader = accelerator.prepare(model, test_loader)
    logger = build_loggers(config, run_dir, accelerator)
    trainer = create_trainer(
        config, collator=collator, accelerator=accelerator, model=model,
        optimizer=None, scheduler=None, logger=logger, run_dir=run_dir,
    )
    trainer.load_model_state_dict(checkpoint["model_state_dict"])
    trainer.global_step = checkpoint.get("global_step", 0)
    try:
        trainer.test(test_loader)
    finally:
        logger.finish()


if __name__ == "__main__":
    configure_worker()
    main()
