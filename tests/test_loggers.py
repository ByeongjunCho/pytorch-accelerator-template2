import csv
import sys
from pathlib import Path
from types import SimpleNamespace

from src.loggers.csv import CSVLogger
from src.loggers.tensorboard import TensorBoardLogger
from src.loggers.wandb import WandbLogger


def test_csv_logger_records_epoch_metrics_with_zero_based_epoch(tmp_path: Path) -> None:
    logger = CSVLogger(tmp_path / "metrics.csv")
    logger.log_metrics({"train/step_loss": 1.5}, step=3)
    logger.log_epoch_metrics({"train/loss": 1.0, "val/loss": 0.8}, epoch=0, global_step=4)

    with (tmp_path / "metrics.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["step"] == "3"
    assert rows[1]["step"] == "4"
    assert rows[1]["epoch"] == "0"
    assert rows[1]["epoch/train/loss"] == "1.0"
    assert rows[1]["epoch/val/loss"] == "0.8"


def test_tensorboard_logger_uses_epoch_as_epoch_metric_axis() -> None:
    calls = []
    logger = TensorBoardLogger.__new__(TensorBoardLogger)
    logger.writer = SimpleNamespace(add_scalar=lambda *args: calls.append(args))

    logger.log_metrics({"train/step_loss": 1.5}, step=7)
    logger.log_epoch_metrics({"train/loss": 1.0}, epoch=0, global_step=7)

    assert calls == [("train/step_loss", 1.5, 7), ("epoch/train/loss", 1.0, 0)]


def test_wandb_logger_declares_epoch_axis_and_keeps_global_step(monkeypatch, tmp_path: Path) -> None:
    class FakeRun:
        def __init__(self) -> None:
            self.defined = []
            self.logged = []

        def define_metric(self, *args, **kwargs) -> None:
            self.defined.append((args, kwargs))

        def log(self, payload, *, commit) -> None:
            self.logged.append((payload, commit))

        def finish(self) -> None:
            pass

    run = FakeRun()
    init_kwargs = {}
    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=lambda **kwargs: init_kwargs.update(kwargs) or run),
    )
    logger = WandbLogger(
        project="project",
        entity=None,
        name="smoke-run",
        group="smoke-tests",
        run_id="resume-id",
        resume="allow",
        mode="offline",
        run_dir=tmp_path,
        config={},
    )
    logger.log_metrics({"train/step_loss": 1.5}, step=7)
    logger.log_epoch_metrics({"generation/wer": 0.2}, epoch=1, global_step=7)
    logger.log_epoch_metrics({"generation/wer": 0.1}, epoch=3, global_step=7)
    logger.log_metrics({"test/wer": 0.15}, step=7)

    assert (("epoch/*",), {"step_metric": "epoch"}) in run.defined
    assert (("train/*",), {"step_metric": "global_step"}) in run.defined
    assert init_kwargs["group"] == "smoke-tests"
    assert init_kwargs["name"] == "smoke-run"
    assert init_kwargs["id"] == "resume-id"
    assert init_kwargs["resume"] == "allow"
    assert run.logged == [
        ({"global_step": 7, "train/step_loss": 1.5}, True),
        ({"global_step": 7, "epoch": 1, "epoch/generation/wer": 0.2}, True),
        ({"global_step": 7, "epoch": 3, "epoch/generation/wer": 0.1}, True),
        ({"global_step": 7, "test/wer": 0.15}, True),
    ]


def test_csv_appends_when_columns_match_and_keeps_existing_rows(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    CSVLogger(path).log_metrics({"train/step_loss": 1.0}, step=1)
    logger = CSVLogger(path)
    logger.log_metrics({"train/step_loss": 0.5}, step=2)
    logger.log_epoch_metrics({"val/loss": 0.3}, epoch=0, global_step=2)
    logger.log_metrics({"train/step_loss": 0.4}, step=3)

    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["step"] for row in rows] == ["1", "2", "2", "3"]
    assert rows[2]["epoch/val/loss"] == "0.3"
    assert rows[3]["train/step_loss"] == "0.4"
