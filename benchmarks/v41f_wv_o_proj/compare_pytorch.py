"""Compare BF16 wo_a on the 8- or 16-group TP=1 output projection."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch
import torch_npu

import deep_gemm
from deep_gemm.testing.bench import flush_l2_cache


def weights(generator, groups, hidden):
    mid_dim = groups * 1024

    def random_weight(shape):
        return (torch.randn(shape, generator=generator) * 0.02).bfloat16()

    wa = random_weight((groups, 1024, 4096)).npu()
    # One weight scale per 32x32 block. Expand across N for the MX32 GEMM ABI.
    blocks = random_weight((hidden // 32, 32, mid_dim // 32, 32)).float()
    exponents = (blocks.abs().amax(dim=(1, 3)).clamp_min(1e-4) / 448).log2().ceil()
    ob = (blocks / exponents.exp2()[:, None, :, None]).reshape(hidden, mid_dim).to(torch.float8_e4m3fn).npu()
    scales = (exponents + 127).to(torch.uint8).repeat_interleave(32, dim=0).contiguous()
    packed = scales.view(torch.int16).T.contiguous().T.npu()
    native_scales = scales.view(hidden, mid_dim // 64, 2).transpose(0, 1).contiguous().npu()
    return wa, (ob, packed), wa.mT.contiguous(), ob.T.contiguous(), native_scales


def implementations(x, y, wa, wb, wa_kn, wb_kn, wb_scales):
    def finish(mid):
        q, scales = torch_npu.npu_dynamic_mx_quant(
            mid.flatten(1), dst_type=torch.float8_e4m3fn, scale_alg=1)
        return torch_npu.npu_quant_matmul(
            q, wb_kn, wb_scales, pertoken_scale=scales,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu, scale_dtype=torch_npu.float8_e8m0fnu,
            output_dtype=torch.bfloat16, group_sizes=[1, 1, 32])

    def einsum():
        return finish(torch.einsum('mgi,gri->mgr', x, wa))

    def transpose_bmm():
        mid = torch_npu.npu_transpose_batchmatmul(
            x, wa_kn, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2))
        return finish(mid)

    def fused():
        deep_gemm.experimental.v41f_wv_o_proj(x, wa, wb, y)
        return y

    return {'einsum': einsum, 'transpose_bmm': transpose_bmm, 'fused': fused}


def errors(y, ref):
    a, b = y.double(), ref.double()
    assert a.isfinite().all() and b.isfinite().all()
    delta = a - b
    diff = (delta.square().sum() / (a.square().sum() + b.square().sum())).item()
    return dict(diff=diff, rel_l2=(delta.norm() / b.norm()).item(),
                max_abs=delta.abs().max().item(), equal_fraction=(a == b).double().mean().item())


def profile(fns, samples):
    # Each ArgMax identifies the start of exactly one target invocation in the device trace.
    marker = torch.randn(64, 1024, device='npu')
    torch.argmax(marker, dim=1)
    for fn in fns.values():
        for _ in range(3):
            fn()
    torch.npu.synchronize()
    order = []
    names = list(fns)
    for i in range(samples):
        order.extend(names[i % len(names):] + names[:i % len(names)])
    profiler = torch_npu.profiler
    with TemporaryDirectory() as tmp:
        with profiler.profile(
            activities=[profiler.ProfilerActivity.NPU],
            schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
            on_trace_ready=profiler.tensorboard_trace_handler(tmp),
            experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
        ) as prof:
            for name in order:
                torch.argmax(marker, dim=1)
                flush_l2_cache()
                fns[name]()
                torch.npu.synchronize()
            prof.step()
        trace, = Path(tmp).rglob('kernel_details.csv')
        with trace.open() as f:
            rows = list(csv.DictReader(f))

    groups = []
    for row in rows:
        name = row['Name']
        if 'argmax' in name.lower() or 'arg_max' in name.lower():
            groups.append([])
        elif groups:
            groups[-1].append((name, float(row['Duration(us)'])))
    if len(groups) != len(order):
        raise RuntimeError(f'Expected {len(order)} ArgMax markers, got {len(groups)}. Kernels: '
                           f'{sorted({row["Name"] for row in rows})}')
    result = {}
    for impl in fns:
        calls = [call for kind, call in zip(order, groups) if kind == impl]
        sequence = [name for name, _ in calls[0]]
        if not sequence or any([name for name, _ in call] != sequence for call in calls):
            raise RuntimeError(f'Inconsistent {impl} kernel sequence: {calls}')
        durations = [sum(us for _, us in call) for call in calls]
        result[impl] = dict(median_us=median(durations), samples_us=durations, kernels=sequence)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--m', nargs='+', type=int, default=[1, 32, 96, 128, 129, 192, 224, 240, 256, 257, 513, 1024])
    parser.add_argument('--groups', type=int, choices=(8, 16), default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(2026)
    groups = args.groups
    hidden = 7168 if groups == 16 else 5120
    params = weights(generator, groups, hidden)
    results = []
    for m in args.m:
        x = torch.randn((m, groups, 4096), generator=torch.Generator().manual_seed(2026 + m), dtype=torch.bfloat16).npu()
        y = torch.empty((m, hidden), dtype=torch.bfloat16, device='npu')
        fns = implementations(x, y, *params)
        outputs = {name: fn().cpu() for name, fn in fns.items()}
        accuracy = {name: errors(outputs['fused'], outputs[name]) for name in ('einsum', 'transpose_bmm')}
        print(f'M={m} accuracy={accuracy}', flush=True)
        assert all(metrics['diff'] < 1e-4 for metrics in accuracy.values())
        timings = profile(fns, 10)
        results.append(dict(m=m, wo_a_shape=list(params[0].shape), wo_b_shape=list(params[1][0].shape),
                            accuracy=accuracy, timing=timings))
        args.output.write_text(json.dumps(results, indent=2) + '\n')
        print(f'M={m} device us: ' + ', '.join(f'{k}={v["median_us"]:.3f}' for k, v in timings.items()), flush=True)


if __name__ == '__main__':
    main()
