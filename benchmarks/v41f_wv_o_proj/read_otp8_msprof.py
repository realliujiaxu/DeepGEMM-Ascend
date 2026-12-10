"""Export per-target device intervals from profile_otp8.py's rank-local msprof databases."""
import argparse
import csv
import gzip
import re
import sqlite3
from pathlib import Path


def targets(folder, rank, tp1=False):
    db_path, = folder.glob('PROF_*/msprof_*.db')
    with sqlite3.connect(f'{db_path.as_uri()}?mode=ro', uri=True) as db:
        tasks = list(db.execute("""
            SELECT t.startNs, t.endNs,
                   CASE WHEN instr(kernel.value, 'v41f_wv_o_proj_kernel') > 0
                          OR instr(op.value, 'v41f_wv_o_proj_kernel') > 0 THEN 'v41f_wv_o_proj'
                        ELSE COALESCE(op.value, kind.value) END, t.deviceId
            FROM TASK t JOIN STRING_IDS kind ON kind.id=t.taskType
            LEFT JOIN COMPUTE_TASK_INFO i USING(globalTaskId)
            LEFT JOIN STRING_IDS op ON op.id=i.opType
            LEFT JOIN STRING_IDS kernel ON kernel.id=i.name
            WHERE op.id IS NOT NULL OR kernel.id IS NOT NULL OR kind.value='MEMCPY_ASYNC'
            ORDER BY t.startNs"""))
        comm = list(db.execute("""
            SELECT c.startNs, c.endNs, op.value, c.deviceId FROM COMMUNICATION_OP c
            JOIN STRING_IDS op ON op.id=c.opType WHERE c.rankSize=8"""))
    assert {device for *_, device in tasks + comm} == {rank}
    markers = [(start, end, name) for start, end, name, _ in tasks if name in ('ArgMaxV2', 'ArgMin')]
    groups = re.findall(rf'^rank={rank} m=(\d+) mode=(eager|graph) targets=(\d+)$',
                        (folder / 'worker.log').read_text(), re.M)
    assert groups and len(markers) == 2 * (1 + sum(int(n) for _, _, n in groups))
    offset = 2  # The first ArgMax/ArgMin pair warms up the markers.
    for m, mode, count in groups:
        for sample in range(1, int(count) + 1):
            (_, begin, left), (end, _, right) = markers[offset:offset + 2]
            assert (left, right) == ('ArgMaxV2', 'ArgMin')
            ops = sorted((s, e, name) for s, e, name, _ in tasks + comm if begin <= s < end)
            expected = ['MEMCPY_ASYNC' if int(m) == 1 else 'Transpose', 'hcom_alltoall',
                        'TransposeBatchMatMul', 'DynamicMxQuant', 'QuantBatchMatmulV3',
                        'hcom_reducescatter']
            if tp1:
                expected = ['v41f_wv_o_proj']
            # HCCL may append the execution engine. Preserve the original name in the export.
            names = ['_'.join(name.lower().split('_')[:2]) if name.startswith('hcom_') else name
                     for _, _, name in ops]
            assert names == expected, (rank, m, mode, sample, ops)
            assert all(s <= e <= end for s, e, _ in ops)
            for s, e, name in ops:
                yield (int(m), mode, rank, sample, name, s, e, (e - s) / 1000)
            offset += 2


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('traces', type=Path, nargs='+', help='msprof output roots containing rank0 ... rank7')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tp1', action='store_true', help='Expect one fused v41f_wv_o_proj kernel per target')
    args = p.parse_args()
    with gzip.open(args.output, 'wt', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('m', 'mode', 'rank', 'sample', 'op', 'start_ns', 'end_ns', 'duration_us'))
        for path in args.traces:
            for rank in range(8):
                writer.writerows(targets(path.resolve() / f'rank{rank}', rank, args.tp1))
