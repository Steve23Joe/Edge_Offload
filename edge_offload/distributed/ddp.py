import os

import torch
import torch_npu  # noqa: F401  Required to register NPU support in torch.


def setup_ddp():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.npu.set_device(local_rank)
    torch.distributed.init_process_group(
        backend="hccl",
        world_size=world_size,
        rank=rank,
    )
    return rank, local_rank, world_size
