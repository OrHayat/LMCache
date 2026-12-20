# SPDX-License-Identifier: Apache-2.0

"""Tests for the eviction controllers' background thread lifecycle."""

# Standard
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L1EvictionController,
    L2EvictionController,
)
import lmcache.v1.memory_management as memory_management

PAGE = 4096
LAYOUT = MemoryLayoutDesc([torch.Size([1024])], [torch.float32])  # one page


class _WaitObservedEvent(threading.Event):
    def __init__(self):
        super().__init__()
        self.waiting = threading.Event()

    def wait(self, timeout=None):
        self.waiting.set()
        return super().wait(timeout)


@pytest.fixture
def l1_manager():
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=128 * 1024 * 1024,
            use_lazy=torch_dev.is_available(),
            init_size_in_bytes=64 * 1024 * 1024,
            align_bytes=0x1000,
        ),
        write_ttl_seconds=600,
        read_ttl_seconds=300,
    )
    mgr = DramL1Manager(config)
    yield mgr
    mgr.close()


@pytest.mark.parametrize("tier", ["l1", "l2"])
def test_stop_does_not_wait_for_the_next_poll(tier, l1_manager):
    """stop() returns promptly instead of waiting out the 1 s poll interval."""
    if tier == "l1":
        controller = L1EvictionController(
            l1_manager=l1_manager,
            eviction_config=EvictionConfig(eviction_policy="noop"),
        )
    else:
        controller = L2EvictionController([], quota_manager=None)
    controller._stop_flag = _WaitObservedEvent()
    controller.start()
    try:
        assert controller._stop_flag.waiting.wait(5)
    finally:
        started = time.monotonic()
        controller.stop()
        elapsed = time.monotonic() - started

    assert elapsed < 0.5


def _key(index: int) -> ObjectKey:
    return ObjectKey(ObjectKey.IntHash2Bytes(index), "evict-on-demand", 0)


@pytest.fixture
def small_l1(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    mgr = DramL1Manager(
        L1ManagerConfig(
            L1MemoryManagerConfig(size_in_bytes=8 * PAGE, use_lazy=False, shm_name="")
        )
    )
    yield mgr
    mgr.close()


def _write(l1: DramL1Manager, index: int) -> L1Error:
    error, _ = l1.reserve_write([_key(index)], [False], LAYOUT)[_key(index)]
    if error is L1Error.SUCCESS:
        l1.finish_write([_key(index)])
    return error


def _fill(l1: DramL1Manager) -> int:
    """Write keys 0, 1, ... until L1 is full, with no handler; return the count."""
    handler = l1._memory_pressure_handler
    l1.set_memory_pressure_handler(None)
    count = 0
    while _write(l1, count) is L1Error.SUCCESS:
        count += 1
    l1.set_memory_pressure_handler(handler)
    return count


def _is_resident(l1: DramL1Manager, index: int) -> bool:
    if l1.reserve_read([_key(index)])[_key(index)][0] is not L1Error.SUCCESS:
        return False
    l1.finish_read([_key(index)])
    return True


def test_full_l1_without_handler_still_refuses(small_l1):
    """No handler: a write into a full L1 fails, as before."""
    count = _fill(small_l1)
    assert count > 0
    assert _write(small_l1, count) is L1Error.OUT_OF_MEMORY


def test_full_l1_evicts_the_oldest_key_to_admit_a_write(small_l1):
    """A write into a full L1 evicts right away instead of failing."""
    L1EvictionController(small_l1, EvictionConfig(eviction_policy="LRU"))
    count = _fill(small_l1)

    assert _write(small_l1, count) is L1Error.SUCCESS
    assert not _is_resident(small_l1, 0)
    assert _is_resident(small_l1, count)


def test_full_l1_never_evicts_a_key_being_read(small_l1):
    """Read-locked keys are not evicted: the write still fails."""
    L1EvictionController(small_l1, EvictionConfig(eviction_policy="LRU"))
    count = _fill(small_l1)
    small_l1.reserve_read([_key(i) for i in range(count)])

    assert _write(small_l1, count) is L1Error.OUT_OF_MEMORY
    small_l1.finish_read([_key(i) for i in range(count)])
    assert all(_is_resident(small_l1, i) for i in range(count))
