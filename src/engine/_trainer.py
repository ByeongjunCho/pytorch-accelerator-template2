from __future__ import annotations

import logging
import math
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from typing import Callable, Iterable

import torch
from accelerate import Accelerator
from accelerate.data_loader import DataLoaderStateMixin
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.utils.checkpoint import (
    capture_rng_states, is_better, load_checkpoint, restore_rng_states, save_checkpoint,
)
from src.utils.early_stopping import EarlyStoppingState, update_early_stopping


log = logging.getLogger(__name__)


class Trainer:
    """Explicit, accelerator-aware training orchestration for single-optimizer experiments."""

    def __init__(
        self,
        accelerator: Accelerator,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        loss_fn: nn.Module | None,
        metrics: dict[str, Callable],
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        logger,
        run_dir: Path,
        config,
    ) -> None:
        self.accelerator = accelerator
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metrics = metrics
        self.scheduler = scheduler
        self.logger = logger
        self.run_dir = run_dir
        self.config = config

        # Execution state lives here rather than in a separate state abstraction.
        self.current_epoch = 0
        self.global_step = 0
        self.current_metrics: dict[str, float] = {}
        self.should_stop = False
        self.best_checkpoints: list[tuple[float, Path]] = []
        self.early_stopping_state = EarlyStoppingState()

    @staticmethod
    def _batch_limit(loader: Iterable, limit: int | float) -> int:
        total = len(loader)
        if isinstance(limit, int):
            return min(total, limit)
        return min(total, max(1, math.ceil(total * limit)))

    def _limited_batches(self, loader: Iterable, count: int, *, training: bool = False):
        if count == len(loader):
            yield from loader
            return
        prepared = isinstance(loader, DataLoaderStateMixin)
        batches = iter(loader)
        try:
            for index, batch in enumerate(islice(batches, count), start=1):
                if training and prepared and index == count:
                    # Close the final accumulation window even when this epoch stops early.
                    loader.end_of_dataloader = True
                yield batch
        finally:
            if prepared:
                loader.end_of_dataloader = False
                loader.end()

    def _reduce_mean(self, value: torch.Tensor) -> float:
        return self.accelerator.reduce(value.detach().float(), reduction="mean").item()

    def _log_train_step(self, loss: torch.Tensor) -> None:
        if self.global_step % self.config.trainer.log_every_n_steps != 0:
            return
        metrics = {"train/step_loss": self._reduce_mean(loss)}
        metrics["train/lr"] = self.optimizer.param_groups[0]["lr"]
        self.logger.log_metrics(metrics, self.global_step)

    def training_loss(self, batch):
        images, targets = batch
        return self.loss_fn(self.model(images), targets), targets.shape[0]

    def train_epoch(self, loader: Iterable) -> dict[str, float]:
        """Run one epoch: forward, loss, backward, clipping, optimizer, and step logging."""
        self.model.train()
        local_loss_sum, local_count = 0.0, 0
        total_batches = self._batch_limit(loader, self.config.trainer.limit_train_batches)
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(self.current_epoch)
        batches = self._limited_batches(loader, total_batches, training=True)
        accumulation = self.accelerator.gradient_accumulation_steps
        progress_bar = tqdm(
            batches,
            total=total_batches,
            desc=f"Epoch {self.current_epoch + 1}/{self.config.trainer.max_epochs}",
            unit="batch",
            disable=not self.accelerator.is_main_process,
        )
        try:
            for index, batch in enumerate(progress_bar):
                with self.accelerator.accumulate(self.model):
                    loss, batch_weight = self.training_loss(batch)
                    window_start = index - index % accumulation
                    window_size = min(accumulation, total_batches - window_start)
                    self.accelerator.backward(loss * (accumulation / window_size))
                    if self.config.trainer.max_grad_norm is not None and self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.max_grad_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                local_loss_sum += loss.detach().float().item() * batch_weight
                local_count += batch_weight
                if self.accelerator.sync_gradients and not self.accelerator.optimizer_step_was_skipped:
                    self.global_step += 1
                    self._log_train_step(loss)
                    if self.scheduler is not None and self.config.scheduler.interval == "step":
                        self.scheduler.step()
                progress_bar.set_postfix(
                    loss=f"{loss.detach().float().item():.4f}",
                    global_step=self.global_step,
                    lr=f"{self.optimizer.param_groups[0]['lr']:.2g}",
                )
        finally:
            batches.close()
            progress_bar.close()

        totals = torch.tensor([local_loss_sum, local_count], device=self.accelerator.device, dtype=torch.float64)
        totals = self.accelerator.reduce(totals, reduction="sum")
        return {"train/loss": totals[0].item() / totals[1].item()}

    @torch.no_grad()
    def evaluate(self, loader: Iterable, stage: str = "val") -> dict[str, float]:
        """Evaluate a loader using gather_for_metrics so DDP ranks report identical values."""
        self.model.eval()
        loss_sum, sample_count = 0.0, 0
        metric_sums = {name: 0.0 for name in self.metrics}
        limit = getattr(self.config.trainer, f"limit_{stage}_batches")
        for images, targets in self._limited_batches(loader, self._batch_limit(loader, limit)):
            logits = self.model(images)
            loss = self.loss_fn(logits, targets)
            gathered_targets = self.accelerator.gather_for_metrics(targets)
            gathered_logits = self.accelerator.gather_for_metrics(logits)
            gathered_losses = self.accelerator.gather_for_metrics(loss.detach().repeat(targets.shape[0]))
            sample_count += gathered_targets.numel()
            loss_sum += gathered_losses.sum().item()
            for name, metric in self.metrics.items():
                metric_sums[name] += metric(gathered_logits, gathered_targets).item()
        metrics = {f"{stage}/loss": loss_sum / sample_count}
        metrics.update({f"{stage}/{name}": value / sample_count for name, value in metric_sums.items()})
        return metrics

    def test(self, test_loader: Iterable | None) -> dict[str, float] | None:
        """Run an explicitly requested final test; datasets may opt out with None."""
        if test_loader is None:
            return None
        metrics = self.evaluate(test_loader, stage="test")
        self.logger.log_metrics(metrics, self.global_step)
        if self.accelerator.is_main_process:
            log.info("test %s", metrics)
        return metrics

    def model_state_dict(self):
        return self.accelerator.get_state_dict(self.model)

    def load_model_state_dict(self, state_dict) -> None:
        self.accelerator.unwrap_model(self.model).load_state_dict(state_dict)

    def extra_epoch_metrics(self, val_loader, *, loader_index: int | None = None) -> dict[str, float]:
        return {}

    def validation_epoch_metrics(self, val_loader, *, evaluate: bool) -> dict[str, float]:
        if not (
            isinstance(val_loader, (list, tuple))
            and val_loader
            and all(isinstance(loader, DataLoader) for loader in val_loader)
        ):
            metrics = self.evaluate(val_loader, stage="val") if evaluate else {}
            return metrics | self.extra_epoch_metrics(val_loader)
        if len(val_loader) == 1:
            return self.validation_epoch_metrics(val_loader[0], evaluate=evaluate)

        metrics = {}
        for index, loader in enumerate(val_loader, start=1):
            results = self.evaluate(loader, stage="val") if evaluate else {}
            results.update(self.extra_epoch_metrics(loader, loader_index=index))
            if index == 1:
                # Unqualified validation and generation metrics select the first loader.
                metrics.update(results)
            for key, value in results.items():
                stage, _, name = key.partition("/")
                metrics[f"{stage}/loader_{index}/{name}" if name else f"loader_{index}/{stage}"] = value
        return metrics

    def _checkpoint_payload(self) -> dict:
        return {
            "model_state_dict": self.model_state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "scaler_state_dict": self.accelerator.scaler.state_dict() if self.accelerator.scaler else None,
            "rng_states": capture_rng_states(self.accelerator),
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "metrics": self.current_metrics,
            "checkpoint_state": {"best": [(score, str(path)) for score, path in self.best_checkpoints]},
            "early_stopping_state": asdict(self.early_stopping_state),
        }

    def _save(self, path: Path) -> None:
        save_checkpoint(path, self._checkpoint_payload(), self.accelerator)

    def maybe_checkpoint(self) -> None:
        """Save last and monitored top-k state_dict checkpoints after validation."""
        config = self.config.checkpoint
        if not config.enabled:
            return
        score = self.current_metrics.get(config.monitor)
        if score is None and not config.save_last:
            return
        path = None
        should_save = score is not None and config.save_top_k > 0 and (
            len(self.best_checkpoints) < config.save_top_k
            or is_better(score, self.best_checkpoints[-1][0], config.mode)
        )
        if should_save:
            filename = f"epoch={self.current_epoch:03d}-{config.monitor.replace('/', '_')}={score:.4f}.pt"
            path = self.run_dir / "checkpoints" / filename
            self.best_checkpoints.append((score, path))
            self.best_checkpoints.sort(key=lambda item: item[0], reverse=config.mode == "max")
        removed = self.best_checkpoints[config.save_top_k :]
        self.best_checkpoints = self.best_checkpoints[: config.save_top_k]
        if config.save_last:
            self._save(self.run_dir / "checkpoints" / "last.pt")
        if path is not None:
            self._save(path)
        if self.accelerator.is_main_process:
            for _, stale_path in removed:
                if stale_path.parent.resolve() == (self.run_dir / "checkpoints").resolve() and stale_path.exists():
                    stale_path.unlink()

    def maybe_early_stop(self) -> None:
        config = self.config.early_stopping
        if config.enabled:
            score = self.current_metrics.get(config.monitor)
            if score is None:
                return
            self.should_stop = update_early_stopping(
                self.early_stopping_state,
                score,
                config.mode,
                config.patience,
                config.min_delta,
            )

    def fit(self, train_loader: Iterable, val_loader: Iterable, test_loader: Iterable | None = None) -> None:
        """Train with one train loader and evaluate one or more validation loaders in order."""
        max_epochs = self.config.trainer.max_epochs
        if self.accelerator.is_main_process and self.current_epoch < max_epochs:
            print(f"Training epochs {self.current_epoch + 1}–{max_epochs}", flush=True)
        for epoch in range(self.current_epoch, max_epochs):
            self.current_epoch = epoch
            train_metrics = self.train_epoch(train_loader)
            self.current_metrics = dict(train_metrics)
            validate_every = self.config.trainer.validate_every_n_epochs
            self.current_metrics.update(
                self.validation_epoch_metrics(val_loader, evaluate=(epoch + 1) % validate_every == 0)
            )
            self.maybe_early_stop()
            self.logger.log_epoch_metrics(
                self.current_metrics,
                epoch=self.current_epoch,
                global_step=self.global_step,
            )
            if self.scheduler is not None and self.config.scheduler.interval == "epoch":
                self.scheduler.step()
            save_every = self.config.checkpoint.save_every_n_epochs or validate_every
            if (epoch + 1) % save_every == 0:
                self.maybe_checkpoint()
            if self.accelerator.is_main_process:
                log.info("epoch=%d/%d %s", epoch, self.config.trainer.max_epochs, self.current_metrics)
            if self.should_stop:
                break
        if self.config.trainer.test_after_fit:
            self.test(test_loader)

    def resume(self, path: str | Path) -> None:
        checkpoint = load_checkpoint(path, self.accelerator)
        self.load_model_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if self.accelerator.scaler is not None and checkpoint.get("scaler_state_dict") is not None:
            self.accelerator.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if "rng_states" in checkpoint:
            restore_rng_states(checkpoint["rng_states"], self.accelerator)
        self.current_epoch = checkpoint["epoch"] + 1
        self.global_step = checkpoint["global_step"]
        self.current_metrics = checkpoint.get("metrics", {})
        self.best_checkpoints = [(score, Path(path)) for score, path in checkpoint.get("checkpoint_state", {}).get("best", [])]
        self.early_stopping_state = EarlyStoppingState(**checkpoint.get("early_stopping_state", {}))
