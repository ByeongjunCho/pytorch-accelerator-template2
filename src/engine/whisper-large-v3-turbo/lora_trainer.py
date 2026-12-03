from __future__ import annotations

import json
import logging
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from src.metrics.asr import ErrorRate, normalize_english

from .._trainer import Trainer


log = logging.getLogger(__name__)


class WhisperTrainer(Trainer):
    def __init__(self, *args, processor, **kwargs):
        super().__init__(*args, **kwargs)
        self.processor = processor

    def _forward(self, batch):
        return self.model(
            input_features=batch["input_features"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            use_cache=False,
        )

    def training_loss(self, batch):
        return self._forward(batch).loss, batch["labels"].ne(-100).sum().item()

    @torch.no_grad()
    def evaluate(self, loader, stage="val"):
        self.model.eval()
        limit = getattr(self.config.trainer, f"limit_{stage}_batches")
        totals = torch.zeros(2, dtype=torch.float64, device=self.accelerator.device)
        for batch in self._limited_batches(loader, self._batch_limit(loader, limit)):
            labels = batch["labels"]
            logits = self._forward(batch).logits
            losses = F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
            stats = torch.stack((losses.sum(dim=1), labels.ne(-100).sum(dim=1)), dim=1)
            totals += self.accelerator.gather_for_metrics(stats).sum(dim=0)
        return {f"{stage}/loss": (totals[0] / totals[1]).item()}

    def extra_epoch_metrics(self, val_loader, *, loader_index=None):
        every = self.config.trainer.generation.every_n_epochs
        if every and (self.current_epoch + 1) % every == 0:
            filename = f"epoch-{self.current_epoch + 1:03d}"
            if loader_index is not None:
                filename += f"-loader-{loader_index}"
            return self.generate(val_loader, "generation", filename)
        return {}

    def test(self, test_loader):
        if test_loader is None:
            return None
        metrics = self.evaluate(test_loader, "test") | self.generate(test_loader, "test", "test")
        self.logger.log_metrics(metrics, self.global_step)
        if self.accelerator.is_main_process:
            log.info("test %s", metrics)
        return metrics

    @torch.no_grad()
    def generate(self, loader, stage, filename):
        config = self.config.trainer.generation
        limit = config.batch_limit
        if limit == 0:
            return {}
        count = len(loader) if limit == -1 else self._batch_limit(loader, limit)
        self.model.eval()
        model = self.accelerator.unwrap_model(self.model)
        words, characters = ErrorRate(), ErrorRate()
        examples = 0
        path = self.run_dir / "generation" / f"{filename}.jsonl"
        staging = path.with_suffix(".tmp")
        writer = nullcontext()
        if self.accelerator.is_main_process:
            path.parent.mkdir(parents=True, exist_ok=True)
            writer = staging.open("w", encoding="utf-8")
        with writer as output:
            for batch in self._limited_batches(loader, count):
                with self.accelerator.autocast():
                    tokens = model.generate(
                        input_features=batch["input_features"],
                        attention_mask=batch["attention_mask"],
                        language=self.config.data.params["language"],
                        task="transcribe",
                        max_new_tokens=config.max_new_tokens,
                        num_beams=config.num_beams,
                    )
                predictions = self.processor.batch_decode(
                    tokens.cpu(), skip_special_tokens=True, clean_up_tokenization_spaces=False,
                )
                records = self.accelerator.gather_for_metrics(
                    list(zip(batch["ids"], batch["references"], predictions)), use_gather_object=True,
                )
                for item_id, reference, prediction in records:
                    ref, hyp = normalize_english(reference), normalize_english(prediction)
                    words.update(ref.split(), hyp.split())
                    characters.update(ref.replace(" ", ""), hyp.replace(" ", ""))
                    examples += 1
                    if output is not None:
                        output.write(json.dumps({
                            "id": item_id, "reference": reference, "prediction": prediction,
                        }, ensure_ascii=False) + "\n")
        if self.accelerator.is_main_process:
            staging.replace(path)
        return words.metrics(f"{stage}/wer") | characters.metrics(f"{stage}/cer") | {
            f"{stage}/samples": examples,
        }

    def model_state_dict(self):
        from peft import get_peft_model_state_dict

        model = self.accelerator.unwrap_model(self.model)
        return {
            name: tensor.detach().cpu()
            for name, tensor in get_peft_model_state_dict(model, save_embedding_layers=False).items()
        }

    def load_model_state_dict(self, state_dict):
        from peft import set_peft_model_state_dict

        if state_dict.keys() != self.model_state_dict().keys():
            raise ValueError("Checkpoint adapter keys differ from the configured Whisper LoRA.")
        set_peft_model_state_dict(self.accelerator.unwrap_model(self.model), state_dict)
