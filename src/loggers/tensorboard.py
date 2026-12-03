from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


class TensorBoardLogger:
    def __init__(self, log_dir: Path) -> None:
        self.writer = SummaryWriter(log_dir)

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        for name, value in metrics.items():
            self.writer.add_scalar(name, value, step)

    def log_epoch_metrics(self, metrics: dict[str, float], epoch: int, global_step: int) -> None:
        del global_step  # TensorBoard epoch series intentionally uses the epoch axis.
        for name, value in metrics.items():
            self.writer.add_scalar(f"epoch/{name}", value, epoch)

    def finish(self) -> None:
        self.writer.close()
