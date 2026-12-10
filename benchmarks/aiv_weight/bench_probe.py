"""GM -> on-chip streaming bandwidth probe: AIC MTE2 vs AIV GM->UB->L1 vs concurrent.

Every launch moves num_iters * 32 * bytes_per_core bytes regardless of mode, so
the achieved bandwidth of the three modes is directly comparable.
"""

from argparse import ArgumentParser
from functools import partial

import torch
import torch_npu  # noqa: F401

import deep_gemm
from deep_gemm.testing import bench_msprof

MODE_NAMES = {0: 'AIC MTE2 only (GM->L1 nd2nz)', 1: '2x AIV only (GM->UB->L1)', 2: 'AIC 1/3 + 2x AIV 1/3 (v41f pattern)'}


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument('--bytes-per-core-mb', type=int, default=48)
    parser.add_argument('--iters', type=int, default=8)
    parser.add_argument('--num-tests', type=int, default=30)
    args = parser.parse_args()

    bytes_per_core = args.bytes_per_core_mb * 1024 * 1024
    # mode 2 splits into thirds, probe kernel tiles are 128KB
    assert bytes_per_core % (3 * 128 * 1024) == 0
    buf = torch.empty(32 * bytes_per_core, dtype=torch.uint8, device='npu')
    buf.fill_(0x5A)  # content is irrelevant for a bandwidth probe

    total_bytes = 32 * bytes_per_core * args.iters
    print(f'buffer={32 * bytes_per_core >> 30}GiB, {total_bytes >> 30}GiB moved per launch\n')
    for mode in (0, 1, 2):
        prof = bench_msprof(
            partial(deep_gemm.experimental.aiv_bw_probe, buf, mode, args.iters),
            kernel_names='aiv_bw_probe_kernel',
            num_tests=args.num_tests,
            flush_l2=True,
            backend='persistent',
        )
        gbps = total_bytes / prof.dur_ns
        print(f'mode {mode} [{MODE_NAMES[mode]}]: {prof.dur_us:9.1f} us  {gbps:8.1f} GB/s  {prof}', flush=True)


if __name__ == '__main__':
    main()
