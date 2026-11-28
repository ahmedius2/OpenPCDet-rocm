import torch
import torch.nn as nn


class HeightCompression(nn.Module):
    """Flatten a 3D voxel tensor into a 2D BEV feature map.

    The upstream implementation called `spconv.SparseConvTensor.dense()`. Since
    spconv cannot be built for ROCm, all sparse backbones have been removed from
    this fork and no module produces `encoded_spconv_tensor` anymore. The class
    is kept registered so that the leftover configs of removed models fail with
    a clear message instead of a missing-name error.
    """

    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_bev_features = self.model_cfg.NUM_BEV_FEATURES

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                encoded_spconv_tensor: dense (N, C, D, H, W) tensor
        Returns:
            batch_dict:
                spatial_features:

        """
        encoded_spconv_tensor = batch_dict['encoded_spconv_tensor']
        if not isinstance(encoded_spconv_tensor, torch.Tensor):
            raise NotImplementedError(
                'HeightCompression only accepts a dense (N, C, D, H, W) tensor. '
                'Sparse tensors were produced by the spconv backbones, which are '
                'not available in the ROCm build of this repository.'
            )
        spatial_features = encoded_spconv_tensor
        N, C, D, H, W = spatial_features.shape
        spatial_features = spatial_features.view(N, C * D, H, W)
        batch_dict['spatial_features'] = spatial_features
        batch_dict['spatial_features_stride'] = batch_dict['encoded_spconv_tensor_stride']
        return batch_dict
