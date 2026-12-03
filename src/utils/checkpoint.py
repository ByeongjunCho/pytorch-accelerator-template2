from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator

from src.utils.distributed import wait_for_everyone


def save_checkpoint(path: Path, payload: dict[str, Any], accelerator: Accelerator) -> None:
    """Save a CPU state_dict payload exactly once in distributed training."""
    if accelerator.is_main_process:
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_suffix(".tmp")
        torch.save(payload, staging)
        staging.replace(path)
    wait_for_everyone(accelerator)


def load_checkpoint(path: str | Path, accelerator: Accelerator) -> dict[str, Any]:
    return torch.load(path, map_location=accelerator.device, weights_only=True)


def is_better(candidate: float, reference: float, mode: str) -> bool:
    return candidate > reference if mode == "max" else candidate < reference


def capture_rng_states(accelerator: Accelerator) -> list[dict]:
    import random

    import numpy as np
    import torch.distributed as dist

    algorithm, keys, position, has_gauss, cached_gauss = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gauss),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(accelerator.device) if accelerator.device.type == "cuda" else None,
    }
    if accelerator.num_processes == 1:
        return [state]

    states = [None] * accelerator.num_processes
    dist.all_gather_object(states, state)
    return states


def restore_rng_states(states: list[dict], accelerator: Accelerator) -> None:
    import random

    import numpy as np

    if len(states) != accelerator.num_processes:
        raise ValueError("Resuming RNG state requires the checkpoint's world size.")
    state = states[accelerator.process_index]
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and accelerator.device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), accelerator.device)
