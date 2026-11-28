"""GPU (or CPU) implementation of spconv's ``VoxelGenerator``.

spconv only ships CUDA wheels, so the data pipeline uses this instead. The
original implementation (:mod:`.voxel_generator`) is pure NumPy and runs in the
DataLoader workers; this one runs the whole point -> voxel transform with plain
PyTorch ops, so it executes on the GPU (including ROCm). It follows the same
pattern as ``DynamicVoxelVFE``: ``floor`` for the voxel index and
``torch.unique(return_inverse=True, return_counts=True)`` to group points.

Output layout is identical to the NumPy version, so the two are interchangeable:

    voxels:      (M, max_points_per_voxel, C) float32, zero padded
    coordinates: (M, 3) int32, [z_idx, y_idx, x_idx]  (the batch index is added
                 by ``DatasetTemplate.collate_batch``)
    num_points:  (M,) int32

The GPU path is most useful when the point cloud is already a CUDA tensor (no
host round-trip) and when many points/voxels make ``torch.unique``'s parallel
sort win over NumPy's single-threaded one. For small clouds the transfer cost
dominates, so :func:`make_voxel_generator` keeps the NumPy path as the default.
"""
import numpy as np
import torch


class TorchVoxelGenerator:
    """Point -> voxel transform using PyTorch ops on ``device``."""

    def __init__(self, voxel_size, point_cloud_range, max_num_points, max_num_voxels,
                 device='cuda', dtype=torch.float32):
        self.voxel_size = torch.as_tensor(voxel_size, dtype=torch.float64)
        self.point_cloud_range = torch.as_tensor(point_cloud_range, dtype=torch.float64)
        self.max_num_points = int(max_num_points)
        self.max_num_voxels = int(max_num_voxels)
        self.device = torch.device(device)
        self.dtype = dtype

        grid = np.round(
            (np.asarray(point_cloud_range[3:6], dtype=np.float64)
             - np.asarray(point_cloud_range[0:3], dtype=np.float64))
            / np.asarray(voxel_size, dtype=np.float64)
        ).astype(np.int64)
        self.grid_size = np.maximum(grid, 1)
        # Largest x-stride, so a single integer key sorts voxels by (x, y, z).
        self._scale_zyx = torch.tensor([
            int(self.grid_size[1] * self.grid_size[2]),
            int(self.grid_size[2]),
            1,
        ], dtype=torch.int64, device=self.device)

        self._voxel_size = self.voxel_size.to(self.device, dtype)
        self._pcr_min = self.point_cloud_range[0:3].to(self.device, dtype)
        self._grid = torch.as_tensor(self.grid_size, dtype=torch.int64, device=self.device)

    @torch.no_grad()
    def generate(self, points):
        """Convert ``points`` (N, 3 + C) to ``(voxels, coordinates, num_points)``.

        ``points`` may be a NumPy array or a torch tensor; a tensor already on
        ``device`` avoids the host-to-device copy.
        """
        if isinstance(points, np.ndarray):
            points = torch.from_numpy(np.ascontiguousarray(points))
        points = points.to(self.device)

        if points.numel() == 0:
            return self._empty(points.shape[-1])

        # float64 for the index computation: a point sitting exactly on a voxel
        # boundary must land in the same voxel as the NumPy implementation,
        # which uses float64 too. With float32 a handful of boundary points
        # round the other way and change the voxel count.
        voxel_xyz = torch.floor(
            (points[:, 0:3].double() - self.point_cloud_range[0:3].to(self.device).double())
            / self.voxel_size.to(self.device).double()
        ).to(torch.int64)

        valid = ((voxel_xyz >= 0) & (voxel_xyz < self._grid)).all(dim=1)
        if not bool(valid.any()):
            return self._empty(points.shape[-1])
        voxel_xyz = voxel_xyz[valid]
        kept = points[valid]

        # Integer key per point; unique() returns them sorted, which is the
        # voxel order, plus the per-point group index.
        keys = (voxel_xyz * self._scale_zyx).sum(dim=1)
        uniq_keys, inverse, counts = torch.unique(
            keys, return_inverse=True, return_counts=True, sorted=True)

        if uniq_keys.numel() > self.max_num_voxels:
            # Randomly subsample voxels, like spconv does when the cloud
            # produces more voxels than allowed.
            selected = torch.randperm(uniq_keys.numel(), device=self.device)[:self.max_num_voxels]
            selected, _ = torch.sort(selected)
            keep_voxel = torch.zeros(uniq_keys.numel(), dtype=torch.bool, device=self.device)
            keep_voxel[selected] = True
            point_mask = keep_voxel[inverse]
            kept = kept[point_mask]
            inverse = inverse[point_mask]
            # Re-index the surviving voxels back to [0, max_num_voxels).
            remap = torch.full((uniq_keys.numel(),), -1, dtype=torch.long, device=self.device)
            remap[selected] = torch.arange(selected.numel(), device=self.device)
            inverse = remap[inverse]
            uniq_keys = uniq_keys[selected]

        num_voxels = uniq_keys.numel()
        voxels = kept.new_zeros((num_voxels, self.max_num_points, kept.shape[1]))
        num_points = torch.zeros(num_voxels, dtype=torch.int32, device=self.device)

        # Position of each point inside its voxel: rank within the group,
        # computed with a stable sort so the input point order is preserved.
        order = torch.argsort(inverse, stable=True)
        sorted_group = inverse[order]
        sorted_points = kept[order]
        lengths = torch.bincount(sorted_group, minlength=num_voxels)
        starts = torch.zeros(num_voxels, dtype=torch.long, device=self.device)
        starts[1:] = torch.cumsum(lengths, dim=0)[:-1]
        position = torch.arange(sorted_points.shape[0], device=self.device) - starts[sorted_group]

        keep = position < self.max_num_points
        row = sorted_group[keep]
        pos = position[keep]
        voxels[row, pos] = sorted_points[keep]
        num_points = torch.clamp(lengths, max=self.max_num_points).to(torch.int32)

        # Decode keys back to (x, y, z) and return [z, y, x]:
        # `collate_batch` prepends the batch index, so it must not be here.
        x_idx = torch.div(uniq_keys, self._scale_zyx[0], rounding_mode='floor')
        y_idx = torch.div(uniq_keys % self._scale_zyx[0], self._scale_zyx[1], rounding_mode='floor')
        z_idx = uniq_keys % self._scale_zyx[1]
        coordinates = torch.stack([
            z_idx,
            y_idx,
            x_idx,
        ], dim=1).to(torch.int32)

        return voxels.cpu().numpy(), coordinates.cpu().numpy(), num_points.cpu().numpy()

    def _empty(self, num_features):
        return (
            np.zeros((0, self.max_num_points, num_features), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )


def make_voxel_generator(voxel_size, point_cloud_range, max_num_points, max_num_voxels,
                         device=None):
    """Pick a voxel generator: GPU when a CUDA/ROCm device is asked for.

    ``device=None`` or ``'cpu'`` keeps the NumPy path, which is what the
    DataLoader workers use. Note that the GPU path cannot be used from forked
    worker processes (CUDA cannot be re-initialised after a fork), so it only
    works with ``--workers 0``; NumPy with several workers is faster anyway.
    """
    if device is None or str(device) == 'cpu':
        from .voxel_generator import VoxelGenerator
        return VoxelGenerator(voxel_size, point_cloud_range, max_num_points, max_num_voxels)
    return TorchVoxelGenerator(voxel_size, point_cloud_range, max_num_points, max_num_voxels,
                               device=device)
