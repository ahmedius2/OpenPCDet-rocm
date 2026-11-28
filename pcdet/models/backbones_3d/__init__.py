# Sparse / point based 3D backbones (spconv and pointnet2) were removed in the
# ROCm fork. The remaining detectors are pillar/voxel based and use
# `BACKBONE_2D` plus `MAP_TO_BEV` on dense BEV features instead.
__all__ = {}
