from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from src.engine import create_trainer
from src.metrics.asr import ErrorRate, edit_counts, normalize_english
from src.utils import load_config


def test_english_error_metrics_use_corpus_denominator():
    rate = ErrorRate()
    rate.update(normalize_english("The CAT!").split(), normalize_english("The dog?").split())
    rate.update(["a", "longer", "reference"], ["a", "longer", "reference", "extra"])
    assert rate.metrics("wer") == {"wer": 0.4, "wer_sub": 0.2, "wer_del": 0.0, "wer_ins": 0.2}
    assert edit_counts(list("hello"), list("helo")) == (0, 1, 0)


@pytest.mark.parametrize(("limit", "count"), [(-1, 4), (2, 2), (30, 4), (0.3, 2), (0, 0)])
def test_generation_cadence_limit_and_transcripts(tmp_path, limit, count):
    config = load_config(overrides=[
        "experiment=whisper_smoke",
        "trainer.generation.every_n_epochs=2",
        f"trainer.generation.batch_limit={limit}",
    ])
    model = SimpleNamespace(eval=lambda: None, generate=lambda **kwargs: torch.tensor([[1]]))
    accelerator = SimpleNamespace(
        is_main_process=True,
        unwrap_model=lambda item: item,
        autocast=nullcontext,
        gather_for_metrics=lambda items, **kwargs: items,
    )
    processor = SimpleNamespace(batch_decode=lambda tokens, **kwargs: ["a test!"])
    trainer = create_trainer(
        config, collator=SimpleNamespace(processor=processor), accelerator=accelerator,
        model=model, optimizer=None, scheduler=None, logger=None, run_dir=tmp_path,
    )
    loader = [
        {"ids": [str(i)], "references": ["A test"], "input_features": None, "attention_mask": None}
        for i in range(4)
    ]
    assert trainer.extra_epoch_metrics(loader) == {}
    trainer.current_epoch = 1
    metrics = trainer.extra_epoch_metrics(loader)
    artifact = tmp_path / "generation" / "epoch-002.jsonl"
    if count:
        assert metrics["generation/samples"] == count
        assert metrics["generation/wer"] == metrics["generation/cer"] == 0.0
        assert len(artifact.read_text().splitlines()) == count
    else:
        assert metrics == {}
        assert not artifact.exists()


def test_librispeech_experiment_splits_require_disjoint_speakers(tmp_path):
    datasets = pytest.importorskip("datasets")
    from src.data.librispeech import _speaker_disjoint_splits

    files = {}
    for phase, speaker in (("train", 1), ("validation_1", 2), ("validation_2", 2), ("test", 3)):
        path = tmp_path / f"{phase}.parquet"
        datasets.Dataset.from_dict({"id": [phase], "speaker_id": [speaker]}).to_parquet(path)
        files[phase] = str(path)
    cache = tmp_path / "cache"
    train, val, test = _speaker_disjoint_splits(files, cache)
    assert list(train["speaker_id"]) == [1]
    assert [list(part["speaker_id"]) for part in val] == [[2], [2]]
    assert list(test["speaker_id"]) == [3]

    overlap = tmp_path / "overlap.parquet"
    datasets.Dataset.from_dict({"id": ["overlap"], "speaker_id": [1]}).to_parquet(overlap)
    files["test"] = str(overlap)
    with pytest.raises(ValueError, match="disjoint speakers"):
        _speaker_disjoint_splits(files, cache)
