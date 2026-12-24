# SPDX-License-Identifier: Apache-2.0
"""Objects read straight from storage are loaded into a DRAM L1 afterwards."""

# Standard
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock
import threading

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchLockMode,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)


def _key(i: int, group: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes([i]) * 32, model_name="m", kv_rank=0, object_group_id=group
    )


def test_one_no_lock_prefetch_per_object_group_with_its_layout() -> None:
    sm = MagicMock()
    sm.query_prefetch_status.return_value = None
    module = SimpleNamespace(
        _ctx=SimpleNamespace(storage_manager=sm),
        _promotions=deque(),
        _promotions_lock=threading.Lock(),
    )
    layouts = {
        0: MemoryLayoutDesc([torch.Size([4]), torch.Size([2])], [torch.uint8] * 2),
        1: MemoryLayoutDesc([torch.Size([8])], [torch.uint8]),
    }
    keys = [_key(1, 0), _key(2, 0), _key(3, 1)]
    LMCacheDrivenTransferModule._promote_to_l1(module, keys, layouts)
    specs = [c.args[0] for c in sm.submit_prefetch_task.call_args_list]
    assert len(specs) == 2
    for spec in specs:
        assert spec.lock_mode == PrefetchLockMode.NO_LOCK
        (row,) = spec.key_groups
        assert row.layout_desc is layouts[row.object_group_id]
    rows = {s.key_groups[0].object_group_id: s.key_groups[0].keys for s in specs}
    assert rows == {0: keys[:2], 1: keys[2:]}
    assert len(module._promotions) == 2


def test_a_refused_prefetch_is_logged_not_raised() -> None:
    sm = MagicMock()
    sm.submit_prefetch_task.side_effect = RuntimeError("closed")
    module = SimpleNamespace(
        _ctx=SimpleNamespace(storage_manager=sm),
        _promotions=deque(),
        _promotions_lock=threading.Lock(),
    )
    layouts = {0: MemoryLayoutDesc([torch.Size([4])], [torch.uint8])}
    LMCacheDrivenTransferModule._promote_to_l1(module, [_key(1, 0)], layouts)
    assert not module._promotions
