"""Check that the GPU voxelizer matches the NumPy one, and time both.

Run inside the ROCm container:
    python tools/diagnostics/rocm_test_voxelizer_gpu.py
"""
import time

import numpy as np
import torch

from pcdet.datasets.processor.voxel_generator import VoxelGenerator
from pcdet.datasets.processor.voxel_generator_torch import TorchVoxelGenerator


def make_points(n, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([
        rng.uniform(0.0, 70.4, n),
        rng.uniform(-40.0, 40.0, n),
        rng.uniform(-3.0, 1.0, n),
        rng.uniform(0.0, 1.0, n),
    ], axis=1).astype(np.float32)


def compare(name, points, vsize, pcr, max_pts, max_vox, device):
    np_gen = VoxelGenerator(vsize, pcr, max_pts, max_vox)
    gpu_gen = TorchVoxelGenerator(vsize, pcr, max_pts, max_vox, device=device)

    nv, nc, nn = np_gen.generate(points)
    gv, gc, gn = gpu_gen.generate(points)

    assert nv.shape == gv.shape, (name, nv.shape, gv.shape)
    assert np.array_equal(nc, gc), f'{name}: coordinates differ'
    assert np.array_equal(nn, gn), f'{name}: num_points differ'
    # Per-voxel features must match exactly (same points, same order in voxel).
    max_err = float(np.abs(nv - gv).max()) if nv.size else 0.0
    assert max_err == 0.0, f'{name}: features differ by {max_err}'
    print(f'  [ok ] {name:<22} voxels={len(nn):>6} identical  (max_err={max_err})')
    return np_gen, gpu_gen, points


def bench(name, np_gen, gpu_gen, points, device, iters=10):
    np_gen.generate(points)  # warm up
    t = time.time()
    for _ in range(iters):
        np_gen.generate(points)
    np_ms = (time.time() - t) / iters * 1000

    pts_dev = torch.from_numpy(points).to(device)
    gpu_gen.generate(pts_dev)  # warm up
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        gpu_gen.generate(pts_dev)
    torch.cuda.synchronize()
    gpu_cached_ms = (time.time() - t) / iters * 1000

    gpu_gen.generate(points)  # includes host->device copy
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        gpu_gen.generate(points)
    torch.cuda.synchronize()
    gpu_copy_ms = (time.time() - t) / iters * 1000

    print(f'  {name:<22} numpy {np_ms:6.1f} ms | gpu(cached) {gpu_cached_ms:5.1f} ms | '
          f'gpu(+copy) {gpu_copy_ms:5.1f} ms')
    return np_ms, gpu_cached_ms, gpu_copy_ms


def main():
    device = 'cuda'
    assert torch.cuda.is_available(), 'needs a GPU'
    print('device:', torch.cuda.get_device_name(0))
    print('\n[1] equivalence against the NumPy voxelizer')

    kitti_pcr = [0, -40, -3, 70.4, 40, 1]
    # max_num_voxels is large here so no random subsampling happens and the two
    # implementations must agree exactly. The subsampled path is checked below.
    cases = [
        ('pointpillar 0.16', make_points(120000), [0.16, 0.16, 4.0], kitti_pcr, 32, 10_000_000),
        ('voxel 0.05', make_points(120000, 1), [0.05, 0.05, 0.1], kitti_pcr, 5, 10_000_000),
        ('small cloud', make_points(5000, 2), [0.2, 0.2, 0.2], [-10, -10, -5, 20, 20, 5], 8, 10000),
        ('clustered', np.concatenate([
            np.random.default_rng(3).normal([10, 5, 0], 0.3, (3000, 3)),
            np.random.default_rng(4).normal([30, -5, 0], 0.1, (3000, 3)),
        ]).astype(np.float32), [0.5, 0.5, 0.5], kitti_pcr, 5, 40000),
    ]
    prepared = []
    for name, pts, vs, pcr, mp, mv in cases:
        if pts.shape[1] == 3:
            pts = np.concatenate([pts, np.zeros((len(pts), 1), np.float32)], axis=1)
        prepared.append((name, *compare(name, pts, vs, pcr, mp, mv, device)))

    print('\n[1b] subsampling path (random, so shapes/invariants only)')
    pts = make_points(120000, 5)
    for gen_name, gen in (('numpy', VoxelGenerator([0.16, 0.16, 4.0], kitti_pcr, 32, 16000)),
                          ('gpu', TorchVoxelGenerator([0.16, 0.16, 4.0], kitti_pcr, 32, 16000,
                                                      device=device))):
        v, c, n = gen.generate(pts)
        assert len(n) <= 16000, (gen_name, len(n))
        assert v.shape[0] == c.shape[0] == n.shape[0] == len(n)
        assert n.max() <= 32
        # voxel coordinates are [z, y, x] and must be unique and inside the grid
        assert c.shape[1] == 3, f'{gen_name}: expected (N,3) coords, got {c.shape}'
        keys = (c[:, 0].astype(np.int64) * 500 + c[:, 1]) * 440 + c[:, 2]
        assert len(np.unique(keys)) == len(n), f'{gen_name}: duplicate voxels'
        assert c[:, 0].min() >= 0 and c[:, 0].max() < 1       # z (4 m voxels)
        assert c[:, 1].min() >= 0 and c[:, 1].max() < 500     # y
        assert c[:, 2].min() >= 0 and c[:, 2].max() < 440     # x
        print(f'  [ok ] {gen_name:<8} voxels={len(n)} (capped), all coords unique/in-range')

    print('\n[2] timing (mean of 10)')
    for name, np_gen, gpu_gen, pts in prepared:
        bench(name, np_gen, gpu_gen, pts, device)

    print('\nGPU voxelizer matches the NumPy implementation.')


if __name__ == '__main__':
    main()
