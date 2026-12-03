from pathlib import Path


class WandbLogger:
    """Optional logger: imported only when explicitly enabled in YAML."""

    def __init__(
        self,
        project: str,
        entity: str | None,
        name: str | None,
        group: str | None,
        run_id: str | None,
        resume: str | None,
        mode: str,
        run_dir: Path,
        config: dict,
    ) -> None:
        try:
            import wandb
        except ImportError as error:
            raise RuntimeError("Install optional dependency with: pip install '.[wandb]'") from error
        self.run = wandb.init(
            project=project,
            entity=entity,
            name=name,
            group=group,
            id=run_id,
            resume=resume,
            mode=mode,
            dir=str(run_dir),
            config=config,
        )
        self.run.define_metric("global_step")
        self.run.define_metric("train/*", step_metric="global_step")
        self.run.define_metric("test/*", step_metric="global_step")
        self.run.define_metric("epoch")
        self.run.define_metric("epoch/*", step_metric="epoch")

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        # A train batch, epoch summary and test result can share an optimizer step.
        self.run.log({"global_step": step, **metrics}, commit=True)

    def log_epoch_metrics(self, metrics: dict[str, float], epoch: int, global_step: int) -> None:
        epoch_metrics = {f"epoch/{name}": value for name, value in metrics.items()}
        self.run.log({"global_step": global_step, "epoch": epoch, **epoch_metrics}, commit=True)

    def finish(self) -> None:
        self.run.finish()
