"""Time the two TP8 collectives on preallocated BF16 tensors, using eight HCCL ranks."""
import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


def replay(fn, count):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(count):
            fn()
    return graph.replay


def measure(fn, count, samples):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    end.record()
    torch.npu.synchronize()
    timings = []
    for _ in range(samples):
        dist.barrier()
        torch.npu.synchronize()
        t = time.perf_counter_ns()
        start.record()
        fn()
        end.record()
        torch.npu.synchronize()
        wall = (time.perf_counter_ns() - t) / 1000
        timings.append((1000 * start.elapsed_time(end) / count, wall / count))
    return timings


@torch.inference_mode()
def run(args):
    rank = dist.get_rank()
    assert dist.get_world_size() == 8
    results = []
    for m in args.m:
        for name, width in (('all_to_all', 8192), ('reduce_scatter', 7168)):
            send = torch.empty((8, m, width), dtype=torch.bfloat16, device=f'npu:{rank}')
            for dst in range(8):
                send[dst].fill_(rank * 8 + dst)
            if name == 'all_to_all':
                out = torch.empty_like(send)
                def op():
                    dist.all_to_all_single(out, send)
            else:
                send = send.view(8 * m, width)
                out = send.new_empty((m, width))
                def op():
                    dist.reduce_scatter_tensor(out, send, op=dist.ReduceOp.SUM)

            op()
            graph_one = replay(op, 1)
            graph_many = replay(op, args.burst)
            row = dict(m=m, op=name, input_bytes=send.numel()*send.element_size())
            for mode, fn, count in (('eager', op, 1), ('graph', graph_one, 1),
                                    ('graph_burst', graph_many, args.burst)):
                row[mode] = measure(fn, count, args.samples)
            actual = out.cpu()
            if name == 'all_to_all':
                assert all((block == src * 8 + rank).all() for src, block in enumerate(actual))
            else:
                assert (actual == 224 + rank * 8).all()
            results.append(row)
            del graph_one, graph_many, fn
        if rank == 0:
            print(f'Completed M={m}', flush=True)
    group = [None] * 8
    dist.all_gather_object(group, results)
    if rank == 0:
        args.output.write_text(json.dumps(dict(burst=args.burst, samples=args.samples, ranks=group)) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--m', nargs='+', type=int, default=[1, 16, 32, 128, 512])
    p.add_argument('--samples', type=int, default=15)
    p.add_argument('--burst', type=int, default=16)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('hccl', timeout=timedelta(minutes=5))
    try:
        run(args)
    finally:
        dist.destroy_process_group()
