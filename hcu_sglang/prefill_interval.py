from __future__ import annotations

import inspect
import os

MIN_BS_ENV = "SGLANG_HCU_PREFILL_DECODE_INTERVAL_MIN_BS"
TARGET = "sglang.srt.managers.scheduler.Scheduler._should_defer_prefill"


def _configured_min_bs() -> int:
    raw = os.environ.get(MIN_BS_ENV, "0")
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{MIN_BS_ENV} must be a non-negative integer, got {raw!r}") from None
    if value < 0:
        raise ValueError(f"{MIN_BS_ENV} must be a non-negative integer, got {raw!r}")
    return value


def needs_running_batch_gate(method) -> bool:
    if method is None:
        return False
    return "running_batch" not in inspect.signature(method).parameters


def _effective_running_batch(self):
    running_batch = getattr(self, "running_batch", None)
    if running_batch is None:
        return None
    if not running_batch.is_empty() or getattr(self, "enable_hisparse", False):
        return running_batch
    last_batch = getattr(self, "last_batch", None)
    if last_batch is None or last_batch.is_empty():
        return running_batch
    forward_mode = getattr(last_batch, "forward_mode", None)
    if forward_mode is None or not forward_mode.is_extend():
        return running_batch
    return last_batch


def around_should_defer_prefill(original, self):
    if getattr(self, "_prefill_decode_interval_remaining", 0) == 0:
        return False
    running_batch = _effective_running_batch(self)
    if running_batch is None:
        return original(self)
    nothing_decodes = running_batch.is_empty() or running_batch.is_prefill_only
    if running_batch.batch_size() < _configured_min_bs() or (
        nothing_decodes and not getattr(self, "require_mlp_sync", False)
    ):
        self._prefill_decode_interval_remaining = 0
        return False
    return original(self)


def register_hooks() -> None:
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.managers.scheduler import Scheduler

    if not needs_running_batch_gate(getattr(Scheduler, "_should_defer_prefill", None)):
        return
    _configured_min_bs()
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, around_should_defer_prefill, HookType.AROUND)
