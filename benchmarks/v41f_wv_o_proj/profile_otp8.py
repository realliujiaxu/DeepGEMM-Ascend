"""Eight-rank msprof workload. ArgMax and ArgMin delimit each target on device."""
import argparse
import os
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import deep_gemm

from compare_pytorch import weights
from deep_gemm.otp import DPAttentionOProjTP8


@torch.inference_mode()
def profile(token_counts, tp1):
    rank = dist.get_rank()
    torch.set_num_threads(2)
    config = SimpleNamespace(o_groups=16, o_lora_rank=1024, hidden_size=7168,
                             num_attention_heads=128, head_dim=512)
    wa, wb, *_ = weights(torch.Generator().manual_seed(2026), 16, 7168)
    del _
    if tp1:
        output = wa.new_empty((max(token_counts), config.hidden_size))

        def project(inputs, m):
            y = output[:m]
            deep_gemm.experimental.v41f_wv_o_proj(inputs, wa, wb, y)
            return y
    else:
        project = DPAttentionOProjTP8.from_weights(config, wa, *wb, group=dist.group.WORLD, device=wa.device)
        del wa, wb
    x = torch.randn((max(token_counts), 16, 4096), dtype=torch.bfloat16,
                    generator=torch.Generator().manual_seed(3010 + rank)).npu()
    marker = torch.randn(64, 1024, device=x.device)
    torch.argmax(marker, dim=1)
    torch.argmin(marker, dim=1)
    for m in token_counts:
        inputs = x[:m]
        for _ in range(3):
            project(inputs, m)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            graph_output = project(inputs, m)
        for mode in ('eager', 'graph'):
            invoke = graph.replay if mode == 'graph' else lambda: project(inputs, m)
            for _ in range(10):
                invoke()
                dist.barrier()
                torch.npu.synchronize()
                torch.argmax(marker, dim=1)
                invoke()
                torch.argmin(marker, dim=1)
                torch.npu.synchronize()
            print(f'rank={rank} m={m} mode={mode} targets=10', flush=True)
        del graph, graph_output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--m', type=int, nargs='+', default=[1, 16, 32, 128])
    parser.add_argument('--tp1', action='store_true', help='Profile the full fused projection on each DP rank')
    args = parser.parse_args()
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('hccl', timeout=timedelta(minutes=5))
    try:
        profile(args.m, args.tp1)
    finally:
        dist.destroy_process_group()
