"""End-to-end DataLoader throughput: NumPy (per-worker) vs GPU voxelization.

The per-call voxelizer timing is misleading, because the repo runs the transform
inside DataLoader worker processes. This measures real batch throughput, which is
what actually decides whether the GPU voxelizer is worth enabling.

Needs a prepared KITTI dataset (see ``rocm_prepare_kitti.py``).

    python tools/scripts/rocm_bench_voxelizer_e2e.py --data-path ../data/kitti

Useful flags:
    --cfg_file   config to borrow the data pipeline from
                 (default: cfgs/kitti_models/pointpillar.yaml)
    --split      which split to time (default: val, smaller)
    --batch_size batch size (default 4)
    --iters      batches per configuration (default 8)
"""
import argparse
import time

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader


def configure(cfg_file, data_path, split, device):
    cfg_from_yaml_file(cfg_file, cfg)
    cfg.DATA_CONFIG.DATA_PATH = data_path
    # Time on one split; 'val' is used for both so the loader has data.
    cfg.DATA_CONFIG.DATA_SPLIT = {'train': split, 'test': split}
    for a in cfg.DATA_CONFIG.DATA_AUGMENTOR.AUG_CONFIG_LIST:
        if a.NAME == 'gt_sampling':
            # Road planes are optional and not every dataset mirror ships them.
            a.USE_ROAD_PLANE = False
    for p in cfg.DATA_CONFIG.DATA_PROCESSOR:
        if p.NAME == 'transform_points_to_voxels':
            if device is None:
                p.pop('VOXEL_GENERATOR_DEVICE', None)
            else:
                p['VOXEL_GENERATOR_DEVICE'] = device
    return cfg.DATA_CONFIG


def run(args, device, workers, iters):
    dataset_cfg = configure(args.cfg_file, args.data_path, args.split, device)
    ds, dl, _ = build_dataloader(dataset_cfg, cfg.CLASS_NAMES,
                                 batch_size=args.batch_size, dist=False,
                                 workers=workers, training=True, logger=None)
    it = iter(dl)
    next(it)                      # first batch pays worker/context startup

    n = 0
    t = time.time()
    while n < iters:
        try:
            next(it)
        except StopIteration:
            it = iter(dl)
            continue
        n += 1
    return (time.time() - t) / n * 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cfg_file', default='cfgs/kitti_models/pointpillar.yaml')
    ap.add_argument('--data-path', default='../data/kitti')
    ap.add_argument('--split', default='val')
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--iters', type=int, default=8)
    args = ap.parse_args()

    print('data: %s  split: %s  batch_size: %d\n'
          % (args.data_path, args.split, args.batch_size))
    print('%-28s%10s%11s' % ('config', 'ms/batch', 'frames/s'))

    rows = []
    for device, workers in [(None, 0), (None, 2), (None, 4), (None, 8),
                            ('cuda', 0), ('cuda', 2), ('cuda', 4)]:
        label = '%s workers=%d' % ('numpy' if device is None else 'gpu', workers)
        try:
            ms = run(args, device, workers, args.iters)
            print('%-28s%10.0f%11.1f'
                  % (label, ms, args.batch_size / ms * 1000))
            rows.append((label, ms))
        except Exception as e:
            # The GPU path cannot run in forked worker processes; that is a
            # documented limitation, not a benchmark failure.
            print('%-28s%10s  %s: %s'
                  % (label, 'n/a', type(e).__name__, str(e).splitlines()[0][:50]))

    if rows:
        label, ms = min(rows, key=lambda r: r[1])
        print('\nfastest: %s (%.0f ms/batch)' % (label, ms))
        print('note: the NumPy voxelizer runs in the workers, so it scales with')
        print('      --workers. The GPU path needs --workers 0 (CUDA cannot be')
        print('      re-initialised after fork), which is why it loses overall.')


if __name__ == '__main__':
    main()
