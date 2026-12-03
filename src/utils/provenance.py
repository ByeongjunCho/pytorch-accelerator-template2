import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch


def record_environment(run_dir, accelerator, model, config):
    packages = {}
    for name in ("torch", "torchvision", "numpy", "accelerate", "hydra-core", "transformers", "peft", "datasets", "soundfile", "wandb"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    cuda = accelerator.device.type == "cuda"
    info = {
        "python": platform.python_version(),
        "packages": packages,
        "device": str(accelerator.device),
        "device_name": torch.cuda.get_device_name(accelerator.device) if cuda else None,
        "compute_capability": torch.cuda.get_device_capability(accelerator.device) if cuda else None,
        "cuda": torch.version.cuda,
        "world_size": accelerator.num_processes,
        "mixed_precision": accelerator.mixed_precision,
        "pretrained": config.model.params.get("pretrained"),
        "model_revision": getattr(getattr(model, "config", None), "_commit_hash", None)
        or config.model.params.get("revision"),
    }
    (run_dir / "runtime.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def record_data_manifest(run_dir: Path, splits) -> None:
    with (run_dir / "data_manifest.jsonl").open("w", encoding="utf-8") as file:
        for name, loader in splits:
            dataset = loader.dataset
            columns = getattr(dataset, "column_names", ())
            metadata = [key for key in ("id", "speaker_id", "chapter_id") if key in columns]
            examples = dataset.select_columns(metadata) if metadata else ({"id": index} for index in range(len(dataset)))
            for example in examples:
                file.write(json.dumps({"split": name, **example}, ensure_ascii=False) + "\n")
