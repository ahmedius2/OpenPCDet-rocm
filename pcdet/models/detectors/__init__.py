from .detector3d_template import Detector3DTemplate
from .pointpillar import PointPillar
from .centerpoint import CenterPoint
from .pillarnet import PillarNet

# Models removed in the ROCm fork because they depend on spconv, pointnet2 or
# image-specific extras: SECONDNet, SECONDNetIoU, PVRCNN, PVRCNNPlusPlus,
# VoxelRCNN, PointRCNN, CaDDN, PartA2Net, VoxelNeXt, TransFusion, BevFusion,
# MPPNet, MPPNetE2E.

__all__ = {
    'Detector3DTemplate': Detector3DTemplate,
    'PointPillar': PointPillar,
    'CenterPoint': CenterPoint,
    'PillarNet': PillarNet,
}


def build_detector(model_cfg, num_class, dataset):
    model = __all__[model_cfg.NAME](
        model_cfg=model_cfg, num_class=num_class, dataset=dataset
    )

    return model
