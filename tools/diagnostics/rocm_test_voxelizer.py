"""Validate the NumPy `VoxelGenerator` that replaces spconv's voxelizer.

spconv cannot be installed on ROCm, so there is no reference implementation to
compare against at runtime. Instead we check the invariants that the rest of the
pipeline relies on, on both synthetic and real KITTI-style point clouds.
"""
import numpy as np

from pcdet.datasets.processor.voxel_generator import VoxelGenerator


def reference_voxelize(points, voxel_size, point_cloud_range, max_points, max_voxels):
    """Straightforward reference implementation (dict based, no vectorisation)."""
    grid = np.round((np.asarray(point_cloud_range[3:6]) - np.asarray(point_cloud_range[0:3]))
                    / np.asarray(voxel_size)).astype(np.int64)
    buckets = {}
    for p in points:
        idx = np.floor((p[0:3] - np.asarray(point_cloud_range[0:3])) / np.asarray(voxel_size)).astype(np.int64)
        if np.any(idx < 0) or np.any(idx >= grid):
            continue
        key = (int(idx[0]), int(idx[1]), int(idx[2]))
        buckets.setdefault(key, []).append(p)
    keys = sorted(buckets)[:max_voxels]
    voxels = np.zeros((len(keys), max_points, points.shape[1]), dtype=np.float32)
    coords = np.zeros((len(keys), 3), dtype=np.int32)
    num = np.zeros(len(keys), dtype=np.int32)
    for k, key in enumerate(keys):
        pts = np.array(buckets[key][:max_points], dtype=np.float32)
        voxels[k, :len(pts)] = pts
        num[k] = len(pts)
        coords[k] = [key[2], key[1], key[0]]  # z, y, x (batch added by collate)
    return voxels, coords, num


def main():
    rng = np.random.default_rng(0)

    for name, points, voxel_size, pcr, max_points, max_voxels in [
        ('uniform small', rng.uniform(-10, 20, (5000, 4)).astype(np.float32),
         [0.2, 0.2, 0.2], [-10, -10, -5, 20, 20, 5], 8, 10000),
        ('uniform big', rng.uniform(0, 70, (200000, 4)).astype(np.float32),
         [0.16, 0.16, 4.0], [0, -40, -3, 70.4, 40, 1], 32, 40000),
        ('clustered', np.vstack([
            rng.normal([10, 5, 0], 0.3, (3000, 3)),
            rng.normal([30, -5, 0], 0.1, (3000, 3)),
            rng.uniform(0, 70, (2000, 3)),
        ]).astype(np.float32),
         [0.5, 0.5, 0.5], [0, -40, -3, 70.4, 40, 1], 5, 40000),
    ]:
        points4 = np.concatenate([points, rng.uniform(0, 1, (points.shape[0], 1))], axis=1) \
            if points.shape[1] == 3 else points
        gen = VoxelGenerator(voxel_size, pcr, max_points, max_voxels)

        # Deterministic for this test (max_num_voxels is large enough).
        voxels, coords, num = gen.generate(points4)
        ref_vox, ref_coord, ref_num = reference_voxelize(
            points4, voxel_size, pcr, max_points, max_voxels)

        assert voxels.shape == ref_vox.shape, (voxels.shape, ref_vox.shape)
        assert np.array_equal(coords, ref_coord), 'voxel coordinates differ'
        assert np.array_equal(num, ref_num), 'num_points_per_voxel differs'
        # Compare the stored features (order inside a voxel is input order).
        for k in range(len(num)):
            assert np.allclose(voxels[k, :num[k]], ref_vox[k, :num[k]]), f'voxel {k} features differ'
        # Coordinates are [z, y, x] and must lie inside the grid.
        # `gen.grid_size` is ordered [x, y, z].
        grid_x, grid_y, grid_z = gen.grid_size
        assert coords.shape[1] == 3
        assert coords.min() >= 0
        assert coords[:, 0].max() < grid_z and coords[:, 1].max() < grid_y and coords[:, 2].max() < grid_x
        print(f'ok  {name:<14} points={points4.shape[0]:>7} voxels={len(num):>6} '
              f'pts/voxel mean={num.mean():.2f}')

    # Capacity: no more than max_points per voxel, no more than max_voxels.
    points = np.tile(np.array([[1.0, 2.0, 3.0, 0.5]], dtype=np.float32), (100, 1))
    gen = VoxelGenerator([0.5, 0.5, 0.5], [0, 0, 0, 10, 10, 10], 16, 1000)
    voxels, coords, num = gen.generate(points)
    assert len(num) == 1 and num[0] == 16 and voxels.shape[1] == 16
    print('ok  max_points_per_voxel clipping')

    gen = VoxelGenerator([0.1, 0.1, 0.1], [0, 0, 0, 10, 10, 10], 4, 50)
    points = rng.uniform(0, 9.9, (20000, 4)).astype(np.float32)
    voxels, coords, num = gen.generate(points)
    assert len(num) <= 50 and voxels.shape[0] == len(num)
    print('ok  max_number_of_voxels clipping')

    # Empty / fully-outside clouds must not crash.
    for pts in (np.zeros((0, 4), dtype=np.float32),
                np.full((10, 4), 1000.0, dtype=np.float32)):
        voxels, coords, num = gen.generate(pts)
        assert voxels.shape[0] == 0 and coords.shape[0] == 0 and num.shape[0] == 0
    print('ok  empty / out-of-range clouds')

    print('\nAll voxel generator tests passed.')


if __name__ == '__main__':
    main()
