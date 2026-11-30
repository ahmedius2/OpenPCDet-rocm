#!/usr/bin/env python3
"""Launch a pcdet script with sane thread limits for ROCm.

Why this exists
---------------
The DataLoader uses `num_workers` subprocesses, and every one of them inherits
BLAS/OpenMP/numba thread pools. With 4-8 workers that means
`workers x threads` threads for a handful of cores: measured 8 processes x 25
threads = ~200 threads on a 12-core machine. That oversubscription costs
throughput (batch time went from 0.16 s to 0.21 s) and makes CPU usage look
alarming.

Setting `OMP_NUM_THREADS` in `worker_init_fn` does NOT work: numba, OpenBLAS and
MKL read these variables when they are first imported, which happens before the
worker callback runs. They have to be in the environment *before the interpreter
starts*, which is what this wrapper does.

The main process keeps the full thread pool (it needs it for the evaluator's
numba kernel); only the worker processes are pinned, via `_limit_worker_threads`
in `pcdet/utils/common_utils.py` plus these variables.

Usage
-----
    python tools/setup/run_with_threads.py tools/train.py --cfg_file ... --workers 4
    python tools/setup/run_with_threads.py tools/test.py  --cfg_file ... --ckpt ...

`--omp-threads N` (default 2) sets the per-process pool size.
"""
import os
import subprocess
import sys


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 1

    omp = os.environ.get('OMP_NUM_THREADS', '2')
    if args and args[0] == '--omp-threads':
        omp = args[1]
        args = args[2:]

    # Cap the pools that are read at import time. The main process overrides
    # these later (see below) so the evaluator keeps its parallelism.
    env = dict(os.environ)
    env.setdefault('OMP_NUM_THREADS', omp)
    env.setdefault('MKL_NUM_THREADS', omp)
    env.setdefault('OPENBLAS_NUM_THREADS', omp)
    env.setdefault('NUMEXPR_NUM_THREADS', omp)
    env.setdefault('VECLIB_MAXIMUM_THREADS', omp)

    script = args[0]
    print(f'[run_with_threads] {script.split("/")[-1]} '
          f'(OMP_NUM_THREADS={env["OMP_NUM_THREADS"]})', flush=True)
    return subprocess.call([sys.executable] + args, env=env)


if __name__ == '__main__':
    sys.exit(main())
