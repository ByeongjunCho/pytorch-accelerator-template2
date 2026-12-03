import json
import os
import re
import sys
from pathlib import Path

from accelerate import Accelerator
from accelerate.utils import broadcast_object_list
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf


def _run_label(name: str | None, default: str) -> str:
    label = re.sub(r"[^\w.,=+-]+", "-", str(name or "")).strip(".-")
    return label.encode("utf-8")[:120].decode("utf-8", errors="ignore") or default


OmegaConf.register_new_resolver("run_label", _run_label)


def configure_worker() -> None:
    """Keep Hydra's files and Python logging on the main process."""
    if int(os.environ.get("RANK", "0")) != 0:
        sys.argv.extend([
            "hydra.run.dir=.",
            "hydra.output_subdir=null",
            "hydra/job_logging=disabled",
            "hydra/hydra_logging=disabled",
        ])


def run_directory(accelerator: Accelerator) -> Path:
    path = [HydraConfig.get().runtime.output_dir if accelerator.is_main_process else None]
    broadcast_object_list(path)
    return Path(path[0])


def run_sweep_job_in_subprocess(module: str) -> bool:
    """Avoid retaining Accelerate state between Hydra jobs in the local launcher."""
    from subprocess import run

    from hydra.types import RunMode

    hydra = HydraConfig.get()
    if hydra.mode != RunMode.MULTIRUN:
        return False
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Run Hydra multirun from a single parent process.")
    run(
        [sys.executable, "-m", module, "--config-name", hydra.job.config_name,
         *hydra.overrides.task, f"hydra.run.dir={json.dumps(hydra.runtime.output_dir, ensure_ascii=False)}"],
        cwd=hydra.runtime.cwd,
        check=True,
    )
    return True
