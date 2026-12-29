# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.managers.io_struct import AttachHiCacheStorageReqInput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.hooks import HOOKS

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _attach(scheduler):
    target = "sglang.srt.managers.scheduler.Scheduler.attach_hicache_storage_wrapped"
    (guard,) = [
        hook for name, hook, kind in HOOKS if name == target and kind == HookType.AROUND
    ]
    return guard(
        Scheduler.attach_hicache_storage_wrapped,
        scheduler,
        AttachHiCacheStorageReqInput(hicache_storage_backend="file"),
    )


@pytest.mark.parametrize("local_control", [False, True], ids=["python", "rust"])
def test_shared_mlp_rejects_attach_without_waiting_for_a_peer(local_control):
    # Only the idle group's listener has received the request so far, or both
    # groups received it together but the other group has queued work.
    scheduler = SimpleNamespace(
        enable_hierarchical_cache=True,
        tree_cache=SimpleNamespace(enable_storage=False, attach_storage_backend=Mock()),
        is_fully_idle=Mock(return_value=True),
    )
    with get_parallel().override(
        tp_size=4,
        attn_dp_size=2,
        dwdp_size=1,
        enable_dp_attention_local_control_broadcast=local_control,
    ):
        result = _attach(scheduler)
    assert not result.success and "--hicache-storage-backend" in result.message
    scheduler.is_fully_idle.assert_not_called()
    scheduler.tree_cache.attach_storage_backend.assert_not_called()


@pytest.mark.parametrize(
    "attention_dp,dwdp,attached",
    [(1, 1, False), (4, 4, False), (2, 1, True)],
    ids=["plain-tp", "independent-dwdp", "existing-backend"],
)
def test_other_configurations_keep_the_scheduler_idle_check(
    attention_dp, dwdp, attached
):
    scheduler = SimpleNamespace(
        enable_hierarchical_cache=True,
        tree_cache=SimpleNamespace(enable_storage=attached),
        is_fully_idle=Mock(return_value=False),
        waiting_queue=[object()],
        running_batch=SimpleNamespace(reqs=[]),
    )
    with get_parallel().override(tp_size=4, attn_dp_size=attention_dp, dwdp_size=dwdp):
        result = _attach(scheduler)
    assert not result.success and "not idle" in result.message
    scheduler.is_fully_idle.assert_called_once_with()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
