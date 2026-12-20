#!/usr/bin/env python3
"""Fail-fast infrastructure gate for the reference V2 twin process groups."""
from datetime import timedelta
import os

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    timeout = timedelta(seconds=120)
    dist.init_process_group("nccl", timeout=timeout)
    if rank == 0:
        print("[twin-readiness] world PG initialized", flush=True)
    twins = []
    for index in range(2):
        options = torch.distributed.ProcessGroupNCCL.Options()
        options.is_high_priority_stream = True
        twin = dist.new_group(
            ranks=list(range(dist.get_world_size())), backend="nccl",
            pg_options=options, device_id=device, timeout=timeout)
        big = torch.zeros(8 << 20, dtype=torch.float32, device=device)
        dist.all_reduce(big, group=twin)
        small = torch.zeros(1, dtype=torch.float32, device=device)
        dist.all_reduce(small, group=twin)
        torch.cuda.synchronize(device)
        twins.append(twin)
        if rank == 0:
            print(f"[twin-readiness] twin{index} warmups PASS", flush=True)
    dist.barrier()
    if rank == 0:
        print("[twin-readiness] PASS", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
