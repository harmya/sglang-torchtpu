# SPDX-License-Identifier: Apache-2.0
"""Temporarily block runtime HiCache storage attachment with shared-MLP attention DP.

Why: Storage group creation gathers across the world. One attention group can
     enter it while a peer is still scheduling or rejects attach as busy. A
     global control broadcast synchronizes delivery, not the local idle checks.
How: AROUND the scheduler's attach handler, before the idle check. Startup
     configuration and updates on an already attached backend do not create
     new groups here.
Upstream PR or issue: sgl-project/sglang-torchtpu#3189.
Remove when: schedulers agree on attachment at the same step before creating
     storage groups.
"""

from sglang.srt.managers.io_struct import AttachHiCacheStorageReqOutput
from sglang.srt.runtime_context import get_parallel


def guard_runtime_attach(original, scheduler, recv_req):
    parallel = get_parallel()
    if (
        parallel.attn_dp_size > 1
        and parallel.dwdp_size <= 1
        and scheduler.enable_hierarchical_cache
        and not getattr(scheduler.tree_cache, "enable_storage", False)
    ):
        return AttachHiCacheStorageReqOutput(
            success=False,
            message=(
                "TPU attention DP with a shared MLP cannot safely attach HiCache "
                "storage at runtime. Configure --hicache-storage-backend at startup."
            ),
        )
    return original(scheduler, recv_req)
