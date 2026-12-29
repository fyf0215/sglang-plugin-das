from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from hcu_sglang.prefill_interval import (
    MIN_BS_ENV,
    around_should_defer_prefill,
    needs_running_batch_gate,
)


class _Batch:
    def __init__(self, size: int = 0, prefill_only: bool = False):
        self._size = size
        self.is_prefill_only = prefill_only

    def is_empty(self) -> bool:
        return self._size == 0

    def batch_size(self) -> int:
        return self._size


class _Scheduler:
    def __init__(
        self,
        remaining: int,
        batch: _Batch,
        require_mlp_sync: bool = False,
        last_batch=None,
        enable_hisparse: bool = False,
    ):
        self._prefill_decode_interval_remaining = remaining
        self.running_batch = batch
        self.require_mlp_sync = require_mlp_sync
        self.last_batch = last_batch
        self.enable_hisparse = enable_hisparse
        self.original_calls = 0


class _ForwardMode:
    def __init__(self, extend: bool):
        self._extend = extend

    def is_extend(self) -> bool:
        return self._extend


class _LastBatch(_Batch):
    def __init__(self, size: int, extend: bool):
        super().__init__(size)
        self.forward_mode = _ForwardMode(extend)


def _original_should_defer(self) -> bool:
    self.original_calls += 1
    self._prefill_decode_interval_remaining -= 1
    return True


class PrefillIntervalHookTest(unittest.TestCase):
    def test_no_decode_clears_interval(self):
        scheduler = _Scheduler(3, _Batch())
        with patch.dict(os.environ, {MIN_BS_ENV: "0"}):
            self.assertFalse(around_should_defer_prefill(_original_should_defer, scheduler))
        self.assertEqual(scheduler.original_calls, 0)
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)

    def test_prefill_only_batch_clears_interval(self):
        scheduler = _Scheduler(3, _Batch(3, prefill_only=True))
        with patch.dict(os.environ, {MIN_BS_ENV: "0"}):
            self.assertFalse(around_should_defer_prefill(_original_should_defer, scheduler))
        self.assertEqual(scheduler.original_calls, 0)
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)

    def test_decoding_batch_calls_original(self):
        scheduler = _Scheduler(3, _Batch(2))
        with patch.dict(os.environ, {MIN_BS_ENV: "0"}):
            self.assertTrue(around_should_defer_prefill(_original_should_defer, scheduler))
        self.assertEqual(scheduler.original_calls, 1)
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 2)

    def test_min_bs_blocks_small_decode_batch(self):
        scheduler = _Scheduler(3, _Batch(2))
        with patch.dict(os.environ, {MIN_BS_ENV: "8"}):
            self.assertFalse(around_should_defer_prefill(_original_should_defer, scheduler))
        self.assertEqual(scheduler.original_calls, 0)
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)

    def test_min_bs_allows_batch_at_threshold(self):
        scheduler = _Scheduler(3, _Batch(8))
        with patch.dict(os.environ, {MIN_BS_ENV: "8"}):
            self.assertTrue(around_should_defer_prefill(_original_should_defer, scheduler))
        self.assertEqual(scheduler.original_calls, 1)
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 2)

    def test_zero_interval_returns_false(self):
        scheduler = _Scheduler(0, _Batch(4))
        self.assertFalse(around_should_defer_prefill(_original_should_defer, scheduler))
        self.assertEqual(scheduler.original_calls, 0)

    def test_extend_last_batch_counts_as_running_decode_batch(self):
        scheduler = _Scheduler(2, _Batch(), last_batch=_LastBatch(1, extend=True))
        with patch.dict(os.environ, {MIN_BS_ENV: "0"}):
            self.assertTrue(around_should_defer_prefill(_original_should_defer, scheduler))
        self.assertEqual(scheduler.original_calls, 1)
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 1)

    def test_empty_extend_last_batch_does_not_count(self):
        scheduler = _Scheduler(2, _Batch(), last_batch=_LastBatch(0, extend=True))
        with patch.dict(os.environ, {MIN_BS_ENV: "0"}):
            self.assertFalse(around_should_defer_prefill(_original_should_defer, scheduler))
        self.assertEqual(scheduler.original_calls, 0)
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)

    def test_non_extend_last_batch_does_not_count(self):
        scheduler = _Scheduler(2, _Batch(), last_batch=_LastBatch(1, extend=False))
        with patch.dict(os.environ, {MIN_BS_ENV: "0"}):
            self.assertFalse(around_should_defer_prefill(_original_should_defer, scheduler))
        self.assertEqual(scheduler.original_calls, 0)

    def test_hisparse_does_not_use_last_batch_fallback(self):
        scheduler = _Scheduler(
            2, _Batch(), last_batch=_LastBatch(1, extend=True), enable_hisparse=True
        )
        with patch.dict(os.environ, {MIN_BS_ENV: "0"}):
            self.assertFalse(around_should_defer_prefill(_original_should_defer, scheduler))
        self.assertEqual(scheduler.original_calls, 0)

    def test_invalid_min_bs_is_rejected(self):
        for raw in ("-1", "abc"):
            scheduler = _Scheduler(1, _Batch(4))
            with patch.dict(os.environ, {MIN_BS_ENV: raw}):
                with self.assertRaises(ValueError):
                    around_should_defer_prefill(_original_should_defer, scheduler)

    def test_host_gate_detects_legacy_and_fixed_signatures(self):
        def legacy(self):
            return False

        def fixed(self, running_batch):
            return False

        self.assertTrue(needs_running_batch_gate(legacy))
        self.assertFalse(needs_running_batch_gate(fixed))
        self.assertFalse(needs_running_batch_gate(None))


if __name__ == "__main__":
    unittest.main()
