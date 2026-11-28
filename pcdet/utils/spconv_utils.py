import os

import torch

try:
    import spconv_triton.pytorch as spconv
except ImportError as exc:  # pragma: no cover - dependency is optional at import time
    raise ImportError(
        'PillarNet needs sparse convolution. spconv has no ROCm support, but '
        'spconv-triton is a drop-in replacement that runs on Triton backends:\n'
        '    pip install --no-deps spconv-triton\n'
        'Do not let pip pull in the CUDA `triton` wheel on ROCm - torch already '
        'ships the matching pytorch-triton-rocm.'
    ) from exc


def replace_feature(out, new_features):
    """Swap the feature tensor of a SparseConvTensor, keeping indices/shape.

    spconv >= 2.2 deprecates in-place `out.features = ...` for this; it is the
    helper upstream OpenPCDet imports from `pcdet/utils/spconv_utils.py`.
    """
    if out.features.data_ptr() != new_features.data_ptr():
        out = out.replace_feature(new_features)
    return out


def get_conv_output_size(input_size, kernel_size, stride, padding, dilation):
    """Spatial size of a convolution's output, per dimension.

    `input_size`, `kernel_size`, `stride`, `padding` and `dilation` may each be
    an int or a tuple. Same formula as torch.nn.Conv{1,2,3}d.
    """
    return [
        (i + 2 * p - d * (k - 1) - 1) // s + 1
        for i, k, s, p, d in zip(_rep(input_size), _rep(kernel_size),
                                _rep(stride), _rep(padding), _rep(dilation))
    ]


def _rep(value):
    if isinstance(value, (tuple, list)):
        return list(value)
    return [value]


def tensor_to_int_list(tensor):
    """1-D integer CUDA tensor -> python list of ints (device sync)."""
    return [int(v) for v in tensor.reshape(-1).tolist()]


def is_spconv_tensor(x):
    return isinstance(x, spconv.SparseConvTensor)


__all__ = [
    'spconv',
    'replace_feature',
    'get_conv_output_size',
    'tensor_to_int_list',
    'is_spconv_tensor',
    'os',
    'torch',
]
