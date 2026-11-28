from .mppnet_head import MPPNetHead
from .roi_head_template import RoIHeadTemplate

# Removed in the ROCm fork: PartA2FCHead (spconv), PointRCNNHead / PVRCNNHead
# (pointnet2), SECONDHead, VoxelRCNNHead, MPPNetHeadE2E.

__all__ = {
    'RoIHeadTemplate': RoIHeadTemplate,
    'MPPNetHead': MPPNetHead,
}
