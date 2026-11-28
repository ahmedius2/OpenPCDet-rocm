from .detector3d_template import Detector3DTemplate
from .pointpillar import PointPillar
from .centerpoint import CenterPoint
from .mppnet import MPPNet

# Models removed in the ROCm fork because they depend on spconv, pointnet2 or
# image-specific extras: SECONDNet, SECONDNetIoU, PVRCNN, PVRCNNPlusPlus,
# VoxelRCNN, PointRCNN, CaDDN, PartA2Net, PillarNet, VoxelNeXt, TransFusion,
# BevFusion, MPPNetE2E.

__all__ = {
    'Detector3DTemplate': Detector3DTemplate,
    'PointPillar': PointPillar,
    'CenterPoint': CenterPoint,
    'MPPNet': MPPNet,
}


def build_detector(model_cfg, num_class, dataset):
    model = __all__[model_cfg.NAME](
        model_cfg=model_cfg, num_class=num_class, dataset=dataset
    )

    return model
