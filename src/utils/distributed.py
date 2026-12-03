from contextlib import contextmanager

import torch.distributed as dist
from accelerate import Accelerator


def wait_for_everyone(accelerator: Accelerator) -> None:
    if accelerator.device.type == "cpu" and accelerator.num_processes > 1:
        # Let PyTorch select the CPU device for Gloo even on hosts with GPUs.
        dist.barrier()
    else:
        accelerator.wait_for_everyone()


@contextmanager
def main_process_first(accelerator: Accelerator):
    if not accelerator.is_main_process:
        wait_for_everyone(accelerator)
    yield
    if accelerator.is_main_process:
        wait_for_everyone(accelerator)
