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


def test_close_refuses_while_a_view_holds_a_lease(store_and_adapter):
    _, adapter = store_and_adapter
    _lookup(adapter, [_key(1)])
    obj = _placeholder()
    adapter.submit_load_task([_key(1)], [obj])
    with pytest.raises(RuntimeError):
        adapter.close()
    obj.release()
