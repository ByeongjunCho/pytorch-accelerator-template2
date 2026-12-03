from contextlib import nullcontext
from types import SimpleNamespace

import torch
from accelerate import Accelerator
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.engine import Trainer
from src.loggers import CompositeLogger
from src.utils import load_config


def test_batch_limit_supports_integer_and_fraction() -> None:
    batches = [1] * 10
    assert Trainer._batch_limit(batches, 3) == 3
    assert Trainer._batch_limit(batches, 0.2) == 2
    assert Trainer._batch_limit(batches, 0.01) == 1


def test_train_metrics_are_logged_each_zero_based_epoch_without_validation() -> None:
    class FakeLogger:
        def __init__(self) -> None:
            self.epochs = []

        def log_epoch_metrics(self, metrics, epoch, global_step) -> None:
            self.epochs.append((dict(metrics), epoch, global_step))

    trainer = Trainer.__new__(Trainer)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(max_epochs=2, validate_every_n_epochs=2, test_after_fit=False),
        scheduler=SimpleNamespace(interval="epoch"),
        checkpoint=SimpleNamespace(save_every_n_epochs=None),
    )
    trainer.current_epoch = 0
    trainer.global_step = 0
    trainer.current_metrics = {}
    trainer.should_stop = False
    trainer.scheduler = None
    trainer.accelerator = SimpleNamespace(is_main_process=False)
    trainer.logger = FakeLogger()
    trainer.train_epoch = lambda loader: {"train/loss": 1.0}
    trainer.evaluate = lambda loader, stage: {"val/loss": 0.5}
    trainer.maybe_checkpoint = lambda: None
    trainer.maybe_early_stop = lambda: None

    trainer.fit([], [])

    assert trainer.logger.epochs == [
        ({"train/loss": 1.0}, 0, 0),
        ({"train/loss": 1.0, "val/loss": 0.5}, 1, 0),
    ]


def test_progress_bar_is_disabled_off_main_process_and_global_step_follows_accumulation(monkeypatch) -> None:
    progress_bars = []

    class FakeProgressBar:
        def __init__(self, iterable, **kwargs) -> None:
            self.iterable = iterable
            self.kwargs = kwargs
            self.postfixes = []
            progress_bars.append(self)

        def __iter__(self):
            return iter(self.iterable)

        def set_postfix(self, **kwargs) -> None:
            self.postfixes.append(kwargs)

        def close(self) -> None:
            pass

    class FakeAccelerator:
        is_main_process = False
        device = torch.device("cpu")
        gradient_accumulation_steps = 2
        optimizer_step_was_skipped = False

        def __init__(self) -> None:
            self.batch_count = 0
            self.sync_gradients = False

        def accumulate(self, model):
            del model
            self.batch_count += 1
            self.sync_gradients = self.batch_count % 2 == 0
            return nullcontext()

        def backward(self, loss) -> None:
            loss.backward()

        def reduce(self, value, reduction):
            assert reduction in {"mean", "sum"}
            return value

        def clip_grad_norm_(self, parameters, max_norm) -> None:
            del parameters, max_norm

    monkeypatch.setattr("src.engine._trainer.tqdm", FakeProgressBar)
    model = nn.Linear(2, 2)
    trainer = Trainer.__new__(Trainer)
    trainer.accelerator = FakeAccelerator()
    trainer.model = model
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer.loss_fn = nn.CrossEntropyLoss()
    trainer.scheduler = None
    trainer.logger = SimpleNamespace(log_metrics=lambda metrics, step: None)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(
            limit_train_batches=2, max_grad_norm=None, log_every_n_steps=1, max_epochs=1
        ),
        scheduler=SimpleNamespace(interval="epoch"),
        checkpoint=SimpleNamespace(save_every_n_epochs=None),
    )
    trainer.current_epoch = 0
    trainer.global_step = 0

    trainer.train_epoch(
        [(torch.randn(2, 2), torch.tensor([0, 1])), (torch.randn(2, 2), torch.tensor([1, 0]))]
    )

    assert progress_bars[0].kwargs["disable"] is True
    assert progress_bars[0].kwargs["total"] == 2
    assert trainer.global_step == 1
    assert progress_bars[0].postfixes[-1]["global_step"] == 1



def test_capped_loader_flushes_partial_accumulation(tmp_path) -> None:
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=3)
    config = load_config(overrides=["experiment=smoke"])
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    data = TensorDataset(torch.randn(8, 2), torch.arange(8) % 2)
    model, optimizer, loader = accelerator.prepare(model, optimizer, DataLoader(data, batch_size=2))
    trainer = Trainer(
        accelerator, model, optimizer, nn.CrossEntropyLoss(), {}, None,
        CompositeLogger([]), tmp_path, config,
    )

    trainer.train_epoch(loader)
    trainer.current_epoch = 1
    trainer.train_epoch(loader)

    assert trainer.global_step == 2
    assert not accelerator.gradient_state.in_dataloader


def test_validation_loaders_run_in_order_and_keep_primary_metrics(tmp_path) -> None:
    loaders = [DataLoader([1]), DataLoader([2])]
    events = []
    trainer = Trainer(
        SimpleNamespace(), None, None, None, {}, None, None, tmp_path, load_config(),
    )

    def evaluate(loader, stage):
        value = loader.dataset[0]
        events.append(("val", value))
        return {f"{stage}/loss": float(value)}

    def generation(loader, *, loader_index):
        value = loader.dataset[0]
        events.append(("generation", value))
        assert loader_index == value
        return {"generation/wer": value / 10}

    trainer.evaluate = evaluate
    trainer.extra_epoch_metrics = generation

    assert trainer.validation_epoch_metrics(loaders, evaluate=True) == {
        "val/loss": 1.0,
        "generation/wer": 0.1,
        "val/loader_1/loss": 1.0,
        "generation/loader_1/wer": 0.1,
        "val/loader_2/loss": 2.0,
        "generation/loader_2/wer": 0.2,
    }
    assert events == [("val", 1), ("generation", 1), ("val", 2), ("generation", 2)]
