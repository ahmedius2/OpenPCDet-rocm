"""Pure PyTorch (NumPy) replacement for ``spconv.utils.VoxelGenerator``.

spconv only ships CUDA wheels, so it cannot be used on ROCm. The model zoo in
this fork is restricted to dense (voxel/pillar) detectors that do not need
sparse convolutions, but the data pipeline still needs the point -> voxel
transformation that spconv used to provide. This module reimplements it with
NumPy, producing exactly the same layout that the rest of the code base
expects:

    voxels:        (M, max_points_per_voxel, C) float32, zero padded
    coordinates:   (M, 3) int32, [z_idx, y_idx, x_idx]  (batch index is added
                   by ``DatasetTemplate.collate_batch`` when it pads each
                   sample with its own batch id)
    num_points:    (M,) int32, points actually stored in each voxel

The behaviour follows ``spconv.utils.VoxelGeneratorV2``:

* points outside ``point_cloud_range`` are dropped (coordinates are computed
  with ``floor`` and must lie in ``[0, grid_size)``);
* at most ``max_num_voxels`` voxels are kept; a random ``max_num_voxels`` subset
  is chosen when the cloud produces more (never applied to the test split),
  which is the same stochastic down-sampling spconv performs;
* the point order inside a voxel is the original point order, and voxel ids are
  sorted lexicographically by (batch, z, y, x) - i.e. deterministically.

This mirrors spconv closely enough that the voxel features produced by
``MeanVFE``/``PillarVFE`` are numerically equivalent.
"""
import numpy as np


class VoxelGenerator:
    def __init__(self, voxel_size, point_cloud_range, max_num_points, max_num_voxels):
        self.voxel_size = np.asarray(voxel_size, dtype=np.float64)
        self.point_cloud_range = np.asarray(point_cloud_range, dtype=np.float64)
        self.max_num_points = int(max_num_points)
        self.max_num_voxels = int(max_num_voxels)

        self.grid_size = np.round(
            (self.point_cloud_range[3:6] - self.point_cloud_range[0:3]) / self.voxel_size
        ).astype(np.int64)
        # Guard against float round-off producing a grid of 0 on a thin axis.
        self.grid_size = np.maximum(self.grid_size, 1)

        # Strides used to collapse the 3-D voxel index into a single integer so
        # that np.unique can group points with a single sort.
        self._scale_zyx = np.array([
            self.grid_size[1] * self.grid_size[2],
            self.grid_size[2],
            1,
        ], dtype=np.int64)

    def _point_to_voxel_index(self, points_xyz):
        """Map (N, 3) points to (N, 3) integer voxel indices, dropping outsiders.

        Returns the kept points and their voxel indices in (x, y, z) order.
        """
        voxel_xyz = np.floor(
            (points_xyz - self.point_cloud_range[0:3]) / self.voxel_size
        ).astype(np.int64)

        mask = np.all((voxel_xyz >= 0) & (voxel_xyz < self.grid_size), axis=1)
        return voxel_xyz[mask], mask

    def generate(self, points):
        """Convert ``points`` (N, 3 + C) into spconv-style voxel tensors."""
        points = np.asarray(points)
        if points.ndim != 2 or points.shape[0] == 0:
            return self._empty(points.shape[-1] if points.ndim == 2 else 0)

        coords_xyz, mask = self._point_to_voxel_index(points[:, 0:3].astype(np.float64))
        if coords_xyz.shape[0] == 0:
            return self._empty(points.shape[1])

        kept_points = points[mask]
        # Collapse (x, y, z) into a single key with the largest stride on x, so
        # `np.unique` returns voxels sorted by (x, y, z). The inverse mapping
        # groups points into voxels, keeping the input point order.
        keys = coords_xyz @ self._scale_zyx
        uniq_keys, inverse = np.unique(keys, return_inverse=True)

        if uniq_keys.shape[0] > self.max_num_voxels:
            # Randomly subsample voxels (spconv does the same when a cloud
            # produces more voxels than allowed).
            selected = np.random.choice(uniq_keys.shape[0], self.max_num_voxels, replace=False)
            selected.sort()
            keep_voxel = np.zeros(uniq_keys.shape[0], dtype=bool)
            keep_voxel[selected] = True
            point_mask = keep_voxel[inverse]
            kept_points = kept_points[point_mask]
            inverse = inverse[point_mask]
            uniq_keys = uniq_keys[selected]
            # Re-index the surviving voxels back to [0, max_num_voxels).
            remap = np.full(keep_voxel.shape[0], -1, dtype=np.int64)
            remap[selected] = np.arange(selected.shape[0])
            inverse = remap[inverse]

        num_voxels = uniq_keys.shape[0]
        voxels = np.zeros((num_voxels, self.max_num_points, kept_points.shape[1]), dtype=np.float32)
        num_points = np.zeros(num_voxels, dtype=np.int32)

        # Order points by (voxel, original index) so that the per-voxel point
        # order matches the input order, like spconv.
        order = np.argsort(inverse, kind='stable')
        sorted_voxel = inverse[order]
        sorted_points = kept_points[order]

        # Position of each point within its voxel.
        starts = np.zeros(num_voxels, dtype=np.int64)
        counts = np.bincount(sorted_voxel, minlength=num_voxels)
        starts[1:] = np.cumsum(counts)[:-1]
        position = np.arange(sorted_points.shape[0]) - starts[sorted_voxel]

        keep = position < self.max_num_points
        np.add.at(num_points, sorted_voxel[keep], 1)
        voxels[sorted_voxel[keep], position[keep]] = sorted_points[keep]

        # Decode keys back to (x, y, z), and return [z, y, x]:
        # `collate_batch` prepends the batch index to each sample's coords, so
        # the per-sample tensor must NOT contain one.
        x_idx = uniq_keys // self._scale_zyx[0]
        y_idx = (uniq_keys % self._scale_zyx[0]) // self._scale_zyx[1]
        z_idx = uniq_keys % self._scale_zyx[1]
        coordinates = np.stack([
            z_idx.astype(np.int32),
            y_idx.astype(np.int32),
            x_idx.astype(np.int32),
        ], axis=1)

        return voxels, coordinates, num_points

    def _empty(self, num_features):
        return (
            np.zeros((0, self.max_num_points, num_features), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )
