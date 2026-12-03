from collections import Counter
from io import BytesIO
from pathlib import Path

from torch.utils.data import DataLoader


class WhisperCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        import soundfile

        extractor = self.processor.feature_extractor
        waveforms = []
        for row in rows:
            waveform, rate = soundfile.read(BytesIO(row["audio"]["bytes"]), dtype="float32")
            if rate != extractor.sampling_rate or waveform.ndim != 1 or len(waveform) > extractor.n_samples:
                raise ValueError(f"Expected mono Whisper audio within its input window: {row['id']}")
            waveforms.append(waveform)

        audio = extractor(
            waveforms, sampling_rate=extractor.sampling_rate,
            return_attention_mask=True, return_tensors="pt",
        )
        texts = [row["text"] for row in rows]
        tokens = self.processor.tokenizer(texts, padding=True, return_tensors="pt")
        # Whisper shifts labels right and inserts the decoder start token itself.
        labels = tokens.input_ids[:, 1:].masked_fill(tokens.attention_mask[:, 1:] == 0, -100)
        return {
            "input_features": audio.input_features,
            "attention_mask": audio.attention_mask,
            "labels": labels,
            "ids": [row["id"] for row in rows],
            "references": texts,
        }


def _cached_dummy_splits(cache_dir):
    from datasets import Dataset

    pattern = "hf-internal-testing___librispeech_asr_dummy/clean/*/*/librispeech_asr_dummy-validation.arrow"
    paths = sorted(Path(cache_dir).expanduser().glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one cached LibriSpeech Arrow file under {cache_dir}, found {len(paths)}.")
    dataset = Dataset.from_file(str(paths[0]))
    chapters = list(dataset["chapter_id"])
    groups = sorted(Counter(chapters).items(), key=lambda pair: (-pair[1], pair[0]))
    if len(groups) != 3:
        raise ValueError("The cached LibriSpeech example must contain three chapters.")
    train, val, test = [
        [index for index, chapter in enumerate(chapters) if chapter == group] for group, _ in groups
    ]
    midpoint = (len(val) + 1) // 2
    return dataset.select(train), (dataset.select(val[:midpoint]), dataset.select(val[midpoint:])), dataset.select(test)


def _speaker_disjoint_splits(split_files, cache_dir):
    from datasets import Dataset

    required = {"train", "validation_1", "test"}
    if not required <= split_files.keys() <= required | {"validation_2"}:
        raise ValueError("split_files requires train, validation_1 and test, with optional validation_2.")
    names = ["train", *(name for name in ("validation_1", "validation_2") if name in split_files), "test"]
    datasets, speakers, seen_ids = {}, {}, set()
    for name in names:
        files = split_files[name]
        files = [files] if isinstance(files, str) else files
        paths = [Path(file).expanduser() for file in files]
        if not paths or any(not path.is_file() for path in paths):
            raise ValueError(f"{name} requires existing local dataset files.")
        if len(paths) == 1 and paths[0].suffix == ".arrow":
            dataset = Dataset.from_file(str(paths[0]))
        elif all(path.suffix == ".parquet" for path in paths):
            dataset = Dataset.from_parquet([str(path) for path in paths], cache_dir=str(Path(cache_dir).expanduser()))
        else:
            raise ValueError(f"{name} expects one Arrow file or a list of Parquet shards.")
        if not len(dataset):
            raise ValueError(f"{name} is empty.")
        ids = set(dataset["id"])
        if len(ids) != len(dataset) or seen_ids & ids:
            raise ValueError(f"{name} contains duplicate utterance IDs.")
        seen_ids.update(ids)
        speakers[name] = set(dataset["speaker_id"])
        datasets[name] = dataset
    validation_names = names[1:-1]
    val_speakers = set.union(*(speakers[name] for name in validation_names))
    if speakers["train"] & val_speakers or speakers["test"] & (val_speakers | speakers["train"]):
        raise ValueError("Training, validation and test must use disjoint speakers.")
    return datasets["train"], tuple(datasets[name] for name in validation_names), datasets["test"]


def create_librispeech_dataloaders(
    cache_dir, pretrained, language, local_files_only, batch_size, num_workers, pin_memory,
    revision=None, split_files=None,
):
    from datasets import Audio
    from transformers import WhisperProcessor

    if split_files is None:
        train, validation, test = _cached_dummy_splits(cache_dir)
    else:
        train, validation, test = _speaker_disjoint_splits(split_files, cache_dir)

    processor = WhisperProcessor.from_pretrained(
        pretrained, revision=revision, language=language, task="transcribe", local_files_only=local_files_only,
    )
    collate = WhisperCollator(processor)

    def loader(dataset, *, shuffle=False):
        return DataLoader(
            dataset.cast_column("audio", Audio(decode=False)),
            batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
            pin_memory=pin_memory, persistent_workers=num_workers > 0, collate_fn=collate,
        )

    return loader(train, shuffle=True), tuple(loader(dataset) for dataset in validation), loader(test)
