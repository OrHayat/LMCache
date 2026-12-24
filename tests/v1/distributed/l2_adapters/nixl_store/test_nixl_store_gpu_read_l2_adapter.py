# SPDX-License-Identifier: Apache-2.0
"""nixl_store_gpu_read: pins, leases and reads against a fake named store."""

# Standard
from unittest.mock import patch

# Third Party
import pytest
import torch

pytest.importorskip("nixl")

# First Party
from lmcache.v1.distributed.api import ObjectKey  # noqa: E402
from lmcache.v1.distributed.l2_adapters import (  # noqa: E402
    nixl_store_gpu_read_l2_adapter as gpu_read_mod,
)
from lmcache.v1.distributed.l2_adapters.nixl_store_gpu_read_l2_adapter import (  # noqa: E402, E501
    NixlStoreGpuReadL2Adapter,
    NixlStoreGpuReadL2AdapterConfig,
)
from lmcache.v1.memory_management import (  # noqa: E402
    BorrowedMemoryObj,
    MemoryObjMetadata,
)

SIZE = 4096


class _DoneRead:
    def is_finished(self) -> bool:
        return True

    def succeeded(self) -> bool:
        return True


class _FakeStore:
    """The named nixl_store: objects by key (first page, bytes), pin counts."""

    def __init__(self) -> None:
        self.objects: dict[ObjectKey, tuple[int, int]] = {}
        self.pins: dict[ObjectKey, int] = {}
        self.reads: list[tuple[int, list[tuple[ObjectKey, int, int]]]] = []
        self.closed = False
        self.gpu_read_error: str | None = None
        self.in_flight = 0
        self.gpu_reads_ok = self.gpu_reads_failed = self.gpu_read_bytes = 0

    def gpu_reads_in_flight(self) -> int:
        return self.in_flight

    def pin_for_gpu_read(self, keys):
        found = []
        for key in keys:
            hit = self.objects.get(key)
            if hit is not None:
                self.pins[key] = self.pins.get(key, 0) + 1
            found.append(hit)
        return found

    def submit_unlock(self, keys):
        for key in keys:
            self.pins[key] -= 1

    def gpu_read(self, region_id, reads):
        self.reads.append((region_id, reads))
        return _DoneRead()


def _key(i: int) -> ObjectKey:
    return ObjectKey(chunk_hash=bytes([i]) * 32, model_name="m", kv_rank=0)


def _placeholder() -> BorrowedMemoryObj:
    return BorrowedMemoryObj(
        MemoryObjMetadata(torch.Size([SIZE]), torch.uint8, 0, SIZE, 1)
    )


@pytest.fixture
def store_and_adapter():
    store = _FakeStore()
    store.objects = {_key(1): (10, SIZE), _key(2): (20, SIZE)}
    with (
        patch.object(gpu_read_mod, "get_named_nixl_store", return_value=store),
        patch(
            "lmcache.v1.multiprocess.object_group_transfer.nic_dma.add_staging_listener"
        ),
    ):
        adapter = NixlStoreGpuReadL2Adapter(NixlStoreGpuReadL2AdapterConfig("s"))
        yield store, adapter
        with patch(
            "lmcache.v1.multiprocess.object_group_transfer.nic_dma.remove_staging_listener"
        ):
            adapter.close()


def _lookup(adapter, keys):
    task = adapter.submit_lookup_and_lock_task(keys, {})
    return adapter.query_lookup_and_lock_result(task)


def test_lookup_pins_only_stored_keys(store_and_adapter):
    store, adapter = store_and_adapter
    bitmap = _lookup(adapter, [_key(1), _key(3)])
    assert bitmap.test(0) and not bitmap.test(1)
    assert store.pins == {_key(1): 1}


def test_unlock_of_an_unbound_hit_returns_its_pin(store_and_adapter):
    store, adapter = store_and_adapter
    _lookup(adapter, [_key(1)])
    adapter.submit_unlock([_key(1)])
    assert store.pins[_key(1)] == 0


def test_bound_pin_is_returned_by_the_lease_not_the_unlock(store_and_adapter):
    store, adapter = store_and_adapter
    _lookup(adapter, [_key(1)])
    obj = _placeholder()
    task = adapter.submit_load_task([_key(1)], [obj])
    assert adapter.query_load_result(task).test(0)
    adapter.submit_unlock([_key(1)])
    assert store.pins[_key(1)] == 1, "the view still holds the pin"
    obj.release()
    assert store.pins[_key(1)] == 0
    obj.release()
    assert store.pins[_key(1)] == 0, "a lease returns its pin once"


def test_read_many_reads_the_bound_keys_at_their_offsets(store_and_adapter):
    store, adapter = store_and_adapter
    _lookup(adapter, [_key(1), _key(2)])
    objs = [_placeholder(), _placeholder()]
    adapter.submit_load_task([_key(1), _key(2)], objs)
    read = objs[0].read_many(-1, [(objs[0], 0), (objs[1], SIZE)])
    assert read.succeeded()
    assert store.reads == [(-1, [(_key(1), 0, SIZE), (_key(2), SIZE, SIZE)])]
    for obj in objs:
        obj.release()


def _bind(adapter, key):
    _lookup(adapter, [key])
    obj = _placeholder()
    assert adapter.query_load_result(adapter.submit_load_task([key], [obj])).test(0)
    return obj


def test_close_ends_live_leases_and_returns_their_pins(store_and_adapter):
    store, adapter = store_and_adapter
    obj = _bind(adapter, _key(1))
    with patch(
        "lmcache.v1.multiprocess.object_group_transfer.nic_dma.remove_staging_listener"
    ):
        adapter.close()
    assert store.pins[_key(1)] == 0
    assert not obj.is_valid()
    obj.release()
    assert store.pins[_key(1)] == 0, "an ended lease returns no second pin"


def test_close_refuses_while_a_gpu_read_runs(store_and_adapter):
    store, adapter = store_and_adapter
    obj = _bind(adapter, _key(1))
    store.in_flight = 1
    with patch.object(gpu_read_mod, "_CLOSE_WAIT_S", 0.0), pytest.raises(RuntimeError):
        adapter.close()
    assert obj.is_valid(), "a running read keeps its lease"
    store.in_flight = 0
    obj.release()


def test_a_closed_store_is_dropped_with_its_pins(store_and_adapter):
    store, adapter = store_and_adapter
    obj = _bind(adapter, _key(1))
    store.closed = True
    with patch.object(gpu_read_mod, "get_named_nixl_store", return_value=None):
        assert not _lookup(adapter, [_key(2)]).test(0)
    assert not obj.read_many(-1, [(obj, 0)]).succeeded()
    obj.release()
    assert store.pins[_key(1)] == 1, "nothing is unlocked on a closed store"
    assert not adapter.report_status()["is_healthy"]


def test_a_page_is_readable_until_its_last_lease_ends(store_and_adapter):
    store, adapter = store_and_adapter
    first, second = _bind(adapter, _key(1)), _bind(adapter, _key(1))
    first.release()
    assert second.read_many(-1, [(second, 0)]).succeeded()
    second.release()
    assert store.pins[_key(1)] == 0
    assert adapter._pages == {}


def test_two_readers_of_one_store_are_refused(store_and_adapter):
    with pytest.raises(ValueError):
        NixlStoreGpuReadL2Adapter(NixlStoreGpuReadL2AdapterConfig("s"))


def test_a_missing_store_misses_and_reports_unhealthy():
    with patch.object(gpu_read_mod, "get_named_nixl_store", return_value=None):
        adapter = NixlStoreGpuReadL2Adapter(NixlStoreGpuReadL2AdapterConfig("x"))
        try:
            assert not _lookup(adapter, [_key(1)]).test(0)
            status = adapter.report_status()
            assert not status["is_healthy"] and status["error"]
        finally:
            adapter.close()


def test_refused_staging_turns_gpu_reads_off_for_good():
    store = _FakeStore()
    store.objects = {_key(1): (10, SIZE)}
    with (
        patch.object(gpu_read_mod, "get_named_nixl_store", return_value=store),
        patch(
            "lmcache.v1.multiprocess.object_group_transfer.nic_dma.add_staging_listener",
            side_effect=RuntimeError("no VRAM"),
        ) as add,
    ):
        adapter = NixlStoreGpuReadL2Adapter(NixlStoreGpuReadL2AdapterConfig("y"))
        try:
            assert not _lookup(adapter, [_key(1)]).test(0)
            assert not _lookup(adapter, [_key(1)]).test(0)
            assert add.call_count == 1, "a refused store is not retried"
            assert store.pins == {}
            assert not adapter.report_status()["is_healthy"]
        finally:
            adapter.close()
