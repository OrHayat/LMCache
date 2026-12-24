# SPDX-License-Identifier: Apache-2.0
"""Read a nixl_store adapter's objects straight from storage into GPU memory.

A lookup hit is not copied into a DRAM L1: the shadow L1 keeps a placeholder
bound to the stored object, and the retrieve reads it from storage into the
GPU staging buffer with one NIXL transfer (``VRAM`` <- ``OBJ``), through the
NIC DMA engine. Stores still go to the named nixl_store adapter through the
DRAM L1. List this adapter before that one, so its lookup hits win.
"""

# Standard
from collections import deque
from collections.abc import Sequence
from typing import Any, Optional, cast
import threading

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc, L2StoreResult
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.nixl_store_l2_adapter import (
    NixlStoreL2Adapter,
    get_named_nixl_store,
)
from lmcache.v1.memory_management import (
    BorrowedMemoryObj,
    MemoryObj,
    PendingRead,
)
from lmcache.v1.platform import create_event_notifier

logger = init_logger(__name__)


class _FailedRead:
    """A read refused before it was posted."""

    def is_finished(self) -> bool:
        return True

    def succeeded(self) -> bool:
        return False


class NixlStoreGpuReadL2AdapterConfig(L2AdapterConfigBase):
    """Config: ``store``, the ``name`` of the nixl_store adapter to read."""

    def __init__(self, store: str) -> None:
        if not store:
            raise ValueError("nixl_store_gpu_read needs the store's name")
        self.store = store

    @classmethod
    def from_dict(cls, d: dict) -> "NixlStoreGpuReadL2AdapterConfig":
        store = d.get("store", "")
        if not isinstance(store, str):
            raise ValueError("store must be a string")
        return cls(store=store)

    @classmethod
    def help(cls) -> str:
        return (
            "nixl_store_gpu_read L2 adapter config fields:\n"
            "- store (str): name of a nixl_store adapter (object backend) "
            "whose objects are read straight into GPU memory (required). "
            "Needs a SHADOW L1 (segment dram) and must be listed before "
            "that nixl_store adapter."
        )

    def get_wanted_l1_memory_tags(self) -> tuple[MemoryTags, ...]:
        """Return ``(DRAM, SHADOW)``: hits are placeholders in the shadow L1."""
        return (MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW),)


class NixlStoreGpuReadL2Adapter(L2AdapterInterface):
    """Lends the named nixl_store's objects to the shadow L1.

    A lookup pins each hit in the store; a load binds the placeholder, and
    the pin becomes its lease, returned when the shadow frees the view. Keys
    a lookup pinned but no load bound are returned by ``submit_unlock``.
    """

    def __init__(self, config: NixlStoreGpuReadL2AdapterConfig) -> None:
        super().__init__()
        self._config = config
        self._source = f"nixl_store:{config.store}"
        self._store: NixlStoreL2Adapter | None = None
        self._store_efd = create_event_notifier()
        self._lookup_efd = create_event_notifier()
        self._load_efd = create_event_notifier()
        self._lock = threading.Lock()
        self._next_task_id = 0
        self._store_results: dict[L2TaskId, L2StoreResult] = {}
        self._lookup_results: dict[L2TaskId, Bitmap] = {}
        self._load_results: dict[L2TaskId, Bitmap] = {}
        # Per key, pins a lookup took and no load bound yet: (page, bytes).
        self._reservations: dict[ObjectKey, deque[tuple[int, int]]] = {}
        # Per key, bound pins still awaiting the prefetch controller's unlock.
        self._bound_pending_unlock: dict[ObjectKey, int] = {}
        # First storage page -> key, for reads of bound placeholders.
        self._key_by_page: dict[int, ObjectKey] = {}
        self._live_leases = 0

    # -- event fds --------------------------------------------------------

    def get_store_event_fd(self) -> int:
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_efd.fileno()

    # -- store: the named nixl_store stores --------------------------------

    def submit_store_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        """Refuse: stores go to the named nixl_store through the DRAM L1."""
        with self._lock:
            task_id = self._new_task_id()
            self._store_results[task_id] = L2StoreResult(False, 0)
        self._store_efd.notify()
        return task_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        with self._lock:
            done, self._store_results = self._store_results, {}
        return done

    # -- lookup -------------------------------------------------------------

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        """Pin each key the store holds; the result is ready at once."""
        bitmap = Bitmap(len(keys))
        store = self._resolve_store()
        found = store.pin_for_gpu_read(keys) if store is not None else []
        with self._lock:
            for i, hit in enumerate(found):
                if hit is None:
                    continue
                self._reservations.setdefault(keys[i], deque()).append(hit)
                bitmap.set(i)
            task_id = self._new_task_id()
            self._lookup_results[task_id] = bitmap
        self._lookup_efd.notify()
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._lookup_results.pop(task_id, None)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        """Return one unbound pin per key; a key a load bound is skipped, its
        lease returns the pin."""
        unpin: list[ObjectKey] = []
        with self._lock:
            for key in keys:
                pending = self._bound_pending_unlock.pop(key, 0)
                if pending > 1:
                    self._bound_pending_unlock[key] = pending - 1
                if pending:
                    continue
                held = self._reservations.get(key)
                if held:
                    held.popleft()
                    if not held:
                        del self._reservations[key]
                    unpin.append(key)
        if unpin and self._store is not None:
            self._store.submit_unlock(unpin)

    # -- load: bind the shadow's placeholders ------------------------------

    def submit_load_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        """Bind each placeholder to its key's stored object and pin."""
        bitmap = Bitmap(len(keys))
        with self._lock:
            for i, (key, obj) in enumerate(zip(keys, objects, strict=True)):
                held = self._reservations.get(key)
                if not held or obj.get_size() > held[0][1]:
                    continue
                page, _ = held.popleft()
                if not held:
                    del self._reservations[key]
                self._bound_pending_unlock[key] = (
                    self._bound_pending_unlock.get(key, 0) + 1
                )
                self._key_by_page[page] = key
                self._live_leases += 1
                ended: list[bool] = []
                cast(BorrowedMemoryObj, obj).bind(
                    (
                        lambda ended=ended: not ended,
                        lambda key=key, ended=ended: self._end_lease(key, ended),
                    ),
                    read_many=self.read_many,
                    address=page,
                    source=self._source,
                )
                bitmap.set(i)
            task_id = self._new_task_id()
            self._load_results[task_id] = bitmap
        self._load_efd.notify()
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._load_results.pop(task_id, None)

    def read_many(
        self,
        region_id: int,
        targets: Sequence[tuple[BorrowedMemoryObj, int]],
    ) -> PendingRead:
        """Read bound objects into a staging region with one NIXL transfer.

        Args:
            region_id: The NIC DMA staging region.
            targets: ``(object, offset in the region)`` pairs this adapter bound.
        """
        store = self._store
        if store is None or not all(obj.is_valid() for obj, _ in targets):
            return _FailedRead()
        with self._lock:
            reads = [
                (self._key_by_page[obj.meta.address], offset, obj.get_size())
                for obj, offset in targets
            ]
        read = store.gpu_read(region_id, reads)
        return read if read is not None else _FailedRead()

    # -- the rest of the contract ------------------------------------------

    def get_memory_tags(self) -> MemoryTags:
        """Return ``(DRAM, REMOTE)``: bytes outside this host's L1s."""
        return MemoryTags(MemorySegment.DRAM, MemoryResidency.REMOTE)

    def report_status(self) -> dict[str, Any]:
        store = self._store
        return {
            "is_healthy": True,
            "type": "NixlStoreGpuReadL2Adapter",
            "store": self._config.store,
            "store_found": store is not None,
            "live_leases": self._live_leases,
            "gpu_reads_ok": store.gpu_reads_ok if store else 0,
            "gpu_reads_failed": store.gpu_reads_failed if store else 0,
            "gpu_read_bytes": store.gpu_read_bytes if store else 0,
        }

    def close(self) -> None:
        """Refuse while a placeholder holds a lease; then drop the pins."""
        with self._lock:
            if self._live_leases:
                raise RuntimeError(
                    "Cannot close NixlStoreGpuReadL2Adapter with live borrowed objects"
                )
            unpin = [k for k, held in self._reservations.items() for _ in held]
            self._reservations.clear()
        store = self._store
        if store is not None:
            if unpin:
                store.submit_unlock(unpin)
            # First Party
            from lmcache.v1.multiprocess.object_group_transfer.nic_dma import (
                remove_staging_listener,
            )

            remove_staging_listener(store)
        self._store_efd.close()
        self._lookup_efd.close()
        self._load_efd.close()

    def _resolve_store(self) -> NixlStoreL2Adapter | None:
        """Find the named store once it exists; it is created after this
        adapter, which is listed first."""
        if self._store is None:
            store = get_named_nixl_store(self._config.store)
            if store is None:
                return None
            # First Party
            from lmcache.v1.multiprocess.object_group_transfer.nic_dma import (
                add_staging_listener,
            )

            add_staging_listener(store)
            self._store = store
        return self._store

    def _end_lease(self, key: ObjectKey, ended: list[bool]) -> None:
        """Return a bound pin once the shadow frees the view; runs once."""
        if ended:
            return
        ended.append(True)
        with self._lock:
            self._live_leases -= 1
        if self._store is not None:
            self._store.submit_unlock([key])

    def _new_task_id(self) -> L2TaskId:
        task_id = self._next_task_id
        self._next_task_id += 1
        return task_id


def _create_nixl_store_gpu_read_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: Optional[L1MemoryDesc] = None,
) -> L2AdapterInterface:
    return NixlStoreGpuReadL2Adapter(cast(NixlStoreGpuReadL2AdapterConfig, config))


register_l2_adapter_type("nixl_store_gpu_read", NixlStoreGpuReadL2AdapterConfig)
register_l2_adapter_factory("nixl_store_gpu_read", _create_nixl_store_gpu_read_adapter)
