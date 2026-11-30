"""Hardware-agnostic accelerator and distributed process-group utilities."""
from __future__ import annotations

import datetime as dt
import os
import torch
import torch.distributed as dist


def detect_backend() -> str:
    """Detect available accelerator backend ('cuda', 'npu', 'mlu', or 'cpu')."""
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_npu  # noqa: F401
        if hasattr(torch, "npu") and torch.npu.is_available():
            return "npu"
    except Exception:
        pass
    try:
        import torch_mlu  # noqa: F401
        if hasattr(torch, "mlu") and torch.mlu.is_available():
            return "mlu"
    except Exception:
        pass
    return "cpu"


def get_device(local_rank: int = 0) -> torch.device:
    """Return the torch.device for the given local rank and set it active."""
    backend = detect_backend()
    if backend == "cuda":
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")
    if backend == "npu":
        torch.npu.set_device(local_rank)
        return torch.device(f"npu:{local_rank}")
    if backend == "mlu":
        torch.mlu.set_device(local_rank)
        return torch.device(f"mlu:{local_rank}")
    return torch.device("cpu")


def init_distributed(timeout_minutes: int = 60) -> tuple[int, int, int, torch.device]:
    """Initialize torch.distributed when launched under torchrun."""
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = get_device(local_rank)

    if world_size > 1 and not dist.is_initialized():
        backend = detect_backend()
        comm_backend = {
            "cuda": "nccl",
            "npu": "hccl",
            "mlu": "cncl",
        }.get(backend, "gloo")
        dist.init_process_group(
            backend=comm_backend,
            timeout=dt.timedelta(minutes=timeout_minutes),
        )
    return rank, local_rank, world_size, device


def synchronize_device() -> None:
    """Synchronize active accelerator stream for accurate latency timing."""
    backend = detect_backend()
    if backend == "cuda":
        torch.cuda.synchronize()
    elif backend == "npu":
        torch.npu.synchronize()
    elif backend == "mlu":
        torch.mlu.synchronize()


def empty_cache() -> None:
    """Release cached allocator memory on the active accelerator."""
    backend = detect_backend()
    if backend == "cuda":
        torch.cuda.empty_cache()
    elif backend == "npu":
        torch.npu.empty_cache()
    elif backend == "mlu":
        torch.mlu.empty_cache()
