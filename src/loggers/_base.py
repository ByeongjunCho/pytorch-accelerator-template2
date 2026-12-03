from __future__ import annotations

from typing import Protocol


class Logger(Protocol):
    def log_metrics(self, metrics: dict[str, float], step: int) -> None: ...

    def log_epoch_metrics(self, metrics: dict[str, float], epoch: int, global_step: int) -> None: ...

    def finish(self) -> None: ...


class CompositeLogger:
    def __init__(self, loggers: list[Logger]) -> None:
        self.loggers = loggers

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        for logger in self.loggers:
            logger.log_metrics(metrics, step)

    def log_epoch_metrics(self, metrics: dict[str, float], epoch: int, global_step: int) -> None:
        for logger in self.loggers:
            logger.log_epoch_metrics(metrics, epoch, global_step)

    def finish(self) -> None:
        for logger in self.loggers:
            logger.finish()
