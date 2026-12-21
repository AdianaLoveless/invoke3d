"""Discover the actual Invoke execution device and size a single isolated job.

Never import PyTorch during node registration. A child sees only the selected
CUDA GPU. Measurements are snapshots, not reservations made by the driver.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Card:
    name: str = "Unknown NVIDIA GPU"
    total_mib: int = 0
    free_mib: int = 0
    source: str = "unavailable"
    # This is the physical selector, not necessarily the current CUDA ordinal.
    visible: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Policy:
    name: str
    min_total: int
    min_free: int
    request_mib: int
    direct: str
    tokens: int
    coarse_max: int
    seal_max: int
    proxy_points: int
    texture_limit: int
    texture_cache: int


# Allow a little variance in the usable capacity of a nominal 10, 16 or 24 GB GPU.
# Keep memory for the desktop and CUDA context on top of the model allocation.
POLICIES = (
    Policy("Low VRAM",         0,     0,  6144,  "6 GB",  80000, 1024, 1024,  4_000_000,  5376,     0),
    Policy("Balanced",      9600,  8064,  8192,  "8 GB", 150000, 1024, 1024,  6_000_000,  7168,  1536),
    Policy("Full Quality", 15360, 12800, 13312, "12 GB", 200000, 1536, 1536, 12_000_000, 11264,  5120),
    Policy("Maximum Detail",23040,19456, 20480, "24 GB", 300000, 1536, 1536, 12_000_000, 17408, 11008),
)
PROFILES = ("Auto", *(p.name for p in POLICIES))


def _selector(index: int) -> str | None:
    mapping = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mapping is None:
        return str(index)
    visible = [item.strip() for item in mapping.split(",")]
    if 0 <= index < len(visible) and visible[index] and visible[index] != "-1":
        return visible[index]
    return None


def _valid(total, free):
    return 0 < total <= 2**24 and 0 <= free <= total


def detect(device=None) -> Card:
    """Prefer Invoke's CUDA ordinal and UUID. CLI checks need no Torch import."""
    if device is not None and getattr(device, "type", "cuda") != "cuda":
        return Card(source="non-CUDA")
    torch = sys.modules.get("torch")
    index = getattr(device, "index", None)
    if torch is not None:
        try:
            if index is None:
                index = torch.cuda.current_device()
            if _selector(index) is None:
                return Card(source="CUDA disabled")
            props = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            total, free = int(total) >> 20, int(free) >> 20
            uuid = str(getattr(props, "uuid", ""))
            if _valid(total, free):
                selector = uuid if uuid.startswith(("GPU-", "MIG-")) else _selector(index)
                return Card(str(props.name), total, free, "CUDA", selector)
        except (RuntimeError, AttributeError, AssertionError, OSError, ValueError, TypeError):
            pass
    selected = _selector(index if isinstance(index, int) else 0)
    if selected is None:
        return Card(source="CUDA disabled")
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-i", selected, "--query-gpu=uuid,name,memory.total,memory.free",
             "--format=csv,noheader,nounits"], stdin=subprocess.DEVNULL, capture_output=True,
            text=True, timeout=4, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        uuid, name, total, free = next(csv.reader(proc.stdout.splitlines(), skipinitialspace=True))
        total, free = int(total), int(free)
        if _valid(total, free):
            return Card(name, total, free, "nvidia-smi", uuid if uuid.startswith("GPU-") else selected)
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error, StopIteration):
        pass
    return Card(visible=selected)


def choose(requested: str, card: Card, *, capacity_only=False) -> Policy:
    if requested not in PROFILES:
        raise ValueError("Choose a 3D Studio GPU profile.")
    available = next(p for p in reversed(POLICIES)
                     if card.total_mib >= p.min_total and (capacity_only or card.free_mib >= p.min_free))
    if requested == "Auto":
        return available
    policy = next(p for p in POLICIES if p.name == requested)
    if not capacity_only and card.total_mib and available.min_total < policy.min_total:
        raise ValueError(f"{requested} needs {policy.min_total:,} MiB total and {policy.min_free:,} MiB free. "
                         f"{card.name} has {card.free_mib:,} of {card.total_mib:,} MiB free. "
                         f"Choose Auto ({available.name}) or free GPU memory.")
    return policy


def plan(requested, device=None, offload=None):
    """Let Invoke evict cached models, then re-measure before selecting Auto."""
    card = detect(device)
    highest = choose(requested, card, capacity_only=True)
    if offload is not None and card.source not in ("non-CUDA", "CUDA disabled"):
        budget = min(highest.request_mib, max(1024, card.total_mib-512)) if card.total_mib else 6144
        offload(budget * 2**20)
        card = detect(device)
    return card, choose(requested, card)


def description(card, policy):
    if card.total_mib:
        return f"{policy.name} · {card.name} · {card.free_mib:,} / {card.total_mib:,} MiB free"
    return f"{policy.name} · GPU memory unavailable ({card.source})"


def record(card, policy):
    data = asdict(card)
    data.pop("visible")  # Do not put unique hardware identifiers in gallery metadata.
    return dict(**data, profile=policy.name)
