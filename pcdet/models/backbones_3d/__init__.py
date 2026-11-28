from .pillar_backbone import PillarBackBone8x, PillarRes18BackBone8x

# spconv-based 3D backbones (SECOND, CenterPoint-voxel, ...) were removed in the
# ROCm fork. PillarNet's backbone is back because spconv-triton provides the
# sparse convolution it needs on AMD hardware.
__all__ = {
    'PillarBackBone8x': PillarBackBone8x,
    'PillarRes18BackBone8x': PillarRes18BackBone8x,
}
