"""M sweep: v41f_wv_o_proj baseline (Wv weights via AIVs at M<=128) vs ablated
variant (Wv weights always via AIC MTE2). Reports duration, achieved bandwidth
and PMU pipe utilization so the AIV-offloading benefit and the crossover point
can be read off directly.
"""

from argparse import ArgumentParser
from functools import partial

import torch
import torch_npu  # noqa: F401

import deep_gemm
from deep_gemm.testing import bench_msprof

M_SWEEP = (32, 64, 96, 128, 160, 192, 224, 240, 256)


def make_o_proj_case(m: int) -> dict:
    x = (
        torch.empty((m, 8, 4096), dtype=torch.float8_e4m3fn, device='npu'),
        torch.empty_strided((m, 8, 64), (1, 64 * m, m), dtype=torch.int16, device='npu'),
    )
    def fp8_pair(shape):
        rows, cols = shape[-2], shape[-1] // 64
        data = torch.empty(shape, dtype=torch.float8_e4m3fn, device='npu')
        sf = torch.empty((*shape[:-2], cols, rows), dtype=torch.int16, device='npu').mT
        return data, sf
    return dict(
        x=x,
        wv_weight=fp8_pair((8, 1024, 4096)),
        o_weight=fp8_pair((5120, 8192)),
        y=torch.empty((m, 5120), dtype=torch.bfloat16, device='npu'),
    )


def init_case(case: dict) -> None:
    for key in ('x', 'wv_weight', 'o_weight'):
        data, sf = case[key]
        data.view(torch.uint8).random_(0, 255)
        sf.view(torch.uint8).random_(0, 255)


def check(case: dict, impl) -> None:
    m, device = case['y'].size(0), case['y'].device
    impl(**case)
    mid = torch.empty((m, 8, 1024), dtype=torch.float8_e4m3fn, device=device)
    sf = torch.empty((128, m), dtype=torch.int16, device=device).mT
    y_ref = torch.empty_like(case['y'])
    deep_gemm.fp8_einsum('bhr,hdr->bhd', case['x'], case['wv_weight'], (mid, sf), recipe=(1, 1, 32))
    deep_gemm.fp8_gemm_nt((mid.flatten(1), sf), case['o_weight'], y_ref, recipe=(1, 1, 32))
    diff = ((case['y'].float() - y_ref.float()).square().sum() / y_ref.float().square().sum().clamp_min(1e-30)).item()
    assert diff < 1e-4, f'M={m} diff={diff}'
    case['y'].zero_()


def bytes_moved(m: int) -> int:
    # Wv: x[m,8,4096] + wv[8,1024,4096]; O: mid[m,8192] (GM side, L2-shared) + o[5120,8192]
    return m * 8 * 4096 + 8 * 1024 * 4096 + m * 8192 + 5120 * 8192


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument('--m', type=int, nargs='+', default=list(M_SWEEP))
    parser.add_argument('--num-tests', type=int, default=30)
    args = parser.parse_args()

    print(f'{"M":>5} {"variant":>9} {"dur_us":>10} {"GB/s":>8} {"mad%":>6} {"aic_mte2%":>9} {"aiv_mte2%":>9} {"aiv_mte3%":>9} {"aiv_vec%":>8}')
    results = {}
    for m in args.m:
        case = make_o_proj_case(m)
        init_case(case)
        for name, impl in (('baseline', deep_gemm.experimental.v41f_wv_o_proj),
                           ('ablate', deep_gemm.experimental.v41f_wv_o_proj_ablate)):
            check(case, impl)
            prof = bench_msprof(
                partial(impl, **case),
                kernel_names=f'v41f_wv_o_proj{"_ablate" if name == "ablate" else ""}_kernel',
                num_tests=args.num_tests,
                flush_l2=True,
                backend='persistent',
            )
            gbps = bytes_moved(m) / prof.dur_ns
            results[(m, name)] = prof.dur_ns
            print(f'{m:>5} {name:>9} {prof.dur_us:>10.2f} {gbps:>8.1f} {prof.aic_mad*100:>6.1f} {prof.aic_mte2*100:>9.1f} '
                  f'{prof.aiv_mte2*100:>9.1f} {prof.aiv_mte3*100:>9.1f} {prof.aiv_vec*100:>8.1f}', flush=True)

    print('\nAIV offloading benefit (baseline vs ablated, negative = AIV path faster):')
    for m in args.m:
        b, a = results[(m, 'baseline')], results[(m, 'ablate')]
        print(f'  M={m:>5}: {(a - b) / b * +100:>7.2f}%  ({a / b:.3f}x)')


if __name__ == '__main__':
    main()
