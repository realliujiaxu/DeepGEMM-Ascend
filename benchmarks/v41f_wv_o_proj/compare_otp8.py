"""Run with torchrun --standalone --nproc-per-node=8 compare_otp8.py --output results.json."""
import argparse
import json
import os
import statistics
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

import deep_gemm
from deep_gemm.otp import DPAttentionOProjTP8
from compare_pytorch import errors, implementations, weights


def capture(fn):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = fn()
    return graph, output


def gather(value):
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value)
    return gathered


def check(x, expected, otp, capacity, bias=None):
    if bias is not None:
        expected = expected + bias
    actual = otp(x, capacity)
    assert actual.shape == expected.shape
    metrics = errors(actual.cpu(), expected.cpu()) if len(x) else None
    results = gather(metrics)
    assert all(r is None or r['diff'] < 1e-4 for r in results), results
    return results


def measure(fns, samples):
    # Barrier is outside the timer. Include Python submission, device completion and both HCCL calls.
    for fn in fns.values():
        for _ in range(3):
            fn()
    torch.npu.synchronize()
    samples_by_impl = {key: [] for key in fns}
    for i in range(samples):
        for name in (list(fns) if i % 2 == 0 else list(reversed(fns))):
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            fns[name]()
            torch.npu.synchronize()
            samples_by_impl[name].append((time.perf_counter_ns() - start) / 1000)
    by_rank = gather(samples_by_impl)
    results = {}
    for name in fns:
        slowest = [max(rank[name][i] for rank in by_rank) for i in range(samples)]
        results[name] = dict(median_us=statistics.median(slowest), max_rank_samples_us=slowest,
                             rank_samples_us=[rank[name] for rank in by_rank])
    return results


@torch.inference_mode()
def run(args):
    rank = dist.get_rank()
    torch.set_num_threads(2)
    cfg = SimpleNamespace(o_groups=16, o_lora_rank=1024, hidden_size=7168, num_attention_heads=128,
                          head_dim=512, quantization_config={'weight_block_size': [32, 32]})
    params = weights(torch.Generator().manual_seed(2026), 16, 7168)
    wa, wb = params[:2]
    kwargs = dict(group=dist.group.WORLD, device=wa.device)
    otp = DPAttentionOProjTP8.from_weights(cfg, wa, *wb, **kwargs)
    # Verify the flattened checkpoint and block-scale path against the packed kernel input.
    codes = wb[1].cpu().contiguous().view(torch.uint8)
    scales = torch.exp2(codes[::32].float() - 127)
    loader = DPAttentionOProjTP8.from_weights(cfg, wa.flatten(0, 1), wb[0], scales, **kwargs)
    for name in ('wa_kn', 'wb_kn', 'wb_scale'):
        a, b = getattr(otp, name), getattr(loader, name)
        assert torch.equal(a.cpu().view(torch.uint8), b.cpu().view(torch.uint8))
    del loader
    capacity = max(8, max(args.m))
    x_all = torch.randn((capacity, 16, 4096), dtype=torch.bfloat16,
                        generator=torch.Generator().manual_seed(3010 + rank)).npu()
    out = x_all.new_empty((capacity, 7168))

    def reference(x):
        y = out[:len(x)]
        if len(x):
            deep_gemm.experimental.v41f_wv_o_proj(x, wa, wb, y)
        return y

    report = dict(local_wo_a=list(otp.wa_kn.mT.shape), local_wo_b=list(otp.wb_kn.T.shape), cases=[])
    bias = torch.linspace(-0.5, 0.5, 7168, dtype=torch.bfloat16).npu()
    otp.bias = bias
    report['unequal_tokens_with_bias'] = check(x_all[:rank], reference(x_all[:rank]), otp, 10, bias)
    report['empty'] = check(x_all[:0], reference(x_all[:0]), otp, 0, bias)
    otp.bias = None
    for m in args.m:
        x = x_all[:m]
        native = implementations(x, out[:m], *params)['transpose_bmm']
        fn = {'tp1': lambda: reference(x), 'otp8': lambda: otp(x, m), 'pytorch_tp1': native}
        row = dict(m=m, total_tokens=8*m, precision=check(x, reference(x), otp, m))
        row['precision_vs_pytorch'] = check(x, native(), otp, m)
        if not args.verify_only:
            row['eager'] = measure(fn, args.samples)
        if args.graph:
            captures = {k: capture(v) for k, v in fn.items()}
            x.neg_()
            for graph, _ in captures.values():
                graph.replay()
            torch.npu.synchronize()
            eager_expected = native().cpu()
            row['graph_precision'] = gather(errors(captures['otp8'][1].cpu(), eager_expected))
            assert max(v['diff'] for v in row['graph_precision']) < 1e-4
            assert errors(captures['tp1'][1].cpu(), eager_expected)['diff'] < 1e-4
            row['graph'] = measure({k: v[0].replay for k, v in captures.items()}, args.samples)
            x.neg_()
            del captures
        report['cases'].append(row)
        if rank == 0:
            args.output.write_text(json.dumps(report, indent=2) + '\n')
            for mode in ('eager', 'graph'):
                if mode in row:
                    print(m, mode, {k: v['median_us'] for k,v in row[mode].items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--samples', type=int, default=30)
    p.add_argument('--m', nargs='+', type=int, default=[1, 16, 32, 128])
    p.add_argument('--graph', action='store_true')
    p.add_argument('--verify-only', action='store_true', help='Check outputs without measuring latency')
    args = p.parse_args()
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('hccl', timeout=timedelta(minutes=5))
    try:
        run(args)
    finally:
        dist.destroy_process_group()
