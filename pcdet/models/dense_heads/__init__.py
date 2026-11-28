from .anchor_head_multi import AnchorHeadMulti
from .anchor_head_single import AnchorHeadSingle
from .anchor_head_template import AnchorHeadTemplate
from .center_head import CenterHead

# Removed in the ROCm fork: VoxelNeXtHead (spconv), TransFusionHead, PointHeadBox,
# PointHeadSimple, PointIntraPartOffsetHead (pointnet2).

__all__ = {
    'AnchorHeadTemplate': AnchorHeadTemplate,
    'AnchorHeadSingle': AnchorHeadSingle,
    'AnchorHeadMulti': AnchorHeadMulti,
    'CenterHead': CenterHead,
}
