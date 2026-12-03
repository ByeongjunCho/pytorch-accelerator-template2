from importlib import import_module

from ._trainer import Trainer


def create_trainer(config, *, collator, accelerator, **kwargs):
    if config.trainer.name == "whisper":
        # The model directory keeps the Hugging Face name, including its hyphens.
        module = import_module(".whisper-large-v3-turbo.lora_trainer", __name__)
        return module.WhisperTrainer(
            config=config, accelerator=accelerator, processor=collator.processor,
            loss_fn=None, metrics={}, **kwargs,
        )
    if config.trainer.name == "classification":
        from src.losses import create_loss
        from src.metrics import create_metric

        loss = create_loss(config.loss.name, **config.loss.params).to(accelerator.device)
        metrics = {item.name: create_metric(item.name, **item.params) for item in config.metrics}
        return Trainer(config=config, accelerator=accelerator, loss_fn=loss, metrics=metrics, **kwargs)
    raise ValueError(f"Unknown trainer '{config.trainer.name}'.")


__all__ = ["Trainer", "create_trainer"]
