"""Small ``torch_scatter`` replacements that run on any PyTorch device.

``torch_scatter`` ships pre-compiled wheels built against a specific CUDA
version, so it is not available for ROCm builds. The dynamic VFE modules only
need ``scatter_mean`` and ``scatter_max`` on a 1-D index tensor, which can be
expressed with plain PyTorch ops, so we provide them here and let the VFE
modules import these instead of hard-depending on ``torch_scatter``.
"""
import torch

try:  # Prefer the real implementation when it is installed (e.g. a CUDA box).
    import torch_scatter as _torch_scatter
except ImportError:  # pragma: no cover - depends on the environment
    _torch_scatter = None


def scatter_sum(src, index, dim=0, dim_size=None):
    """Sum of ``src`` grouped by ``index`` along ``dim``."""
    if _torch_scatter is not None:
        return _torch_scatter.scatter_sum(src, index, dim=dim, dim_size=dim_size)
    if dim != 0:
        raise NotImplementedError('only dim=0 is supported by the ROCm fallback')
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() > 0 else 0
    out = src.new_zeros((dim_size,) + src.shape[1:])
    return out.index_add_(0, index, src)


def scatter_mean(src, index, dim=0, dim_size=None, out=None):
    """Mean of ``src`` grouped by ``index`` along ``dim``."""
    if _torch_scatter is not None:
        return _torch_scatter.scatter_mean(src, index, dim=dim, dim_size=dim_size, out=out)
    if dim != 0:
        raise NotImplementedError('only dim=0 is supported by the ROCm fallback')
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() > 0 else 0
    summed = src.new_zeros((dim_size,) + src.shape[1:]).index_add_(0, index, src)
    counts = torch.zeros(dim_size, device=src.device, dtype=src.dtype).index_add_(
        0, index, torch.ones_like(index, dtype=src.dtype))
    counts = counts.clamp(min=1).view((-1,) + (1,) * (src.dim() - 1))
    result = summed / counts
    if out is not None:
        out.copy_(result)
        return out
    return result


def scatter_max(src, index, dim=0, dim_size=None):
    """Maximum of ``src`` grouped by ``index`` along ``dim``.

    Returns ``(max_values, argmax)`` like ``torch_scatter.scatter_max``.
    """
    if _torch_scatter is not None:
        return _torch_scatter.scatter_max(src, index, dim=dim, dim_size=dim_size)
    if dim != 0:
        raise NotImplementedError('only dim=0 is supported by the ROCm fallback')
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() > 0 else 0

    out_shape = (dim_size,) + src.shape[1:]
    if src.numel() == 0:
        return src.new_zeros(out_shape), torch.zeros(out_shape, dtype=torch.long, device=src.device)

    src_flat = src.reshape(src.shape[0], -1)
    index_flat = index.reshape(-1)
    scatter_idx = index_flat[:, None].expand_as(src_flat)

    values = src.new_full((dim_size, src_flat.shape[1]), float('-inf')).scatter_reduce(
        0, scatter_idx, src_flat, reduce='amax')

    # Recover the index of a maximal element without any Python-side loop:
    # mark non-maximal entries with a huge sentinel and take a per-group min.
    row_ids = torch.arange(src.shape[0], device=src.device)[:, None].expand_as(src_flat)
    is_max = src_flat == values.gather(0, scatter_idx)
    sentinel = torch.iinfo(torch.long).max
    arg = torch.where(is_max, row_ids, torch.full_like(row_ids, sentinel))
    arg = torch.full((dim_size, src_flat.shape[1]), sentinel, dtype=torch.long,
                     device=src.device).scatter_reduce(0, scatter_idx, arg, reduce='amin',
                                                       include_self=True)
    arg = torch.where(arg == sentinel, torch.zeros_like(arg), arg)

    return values.reshape(out_shape), arg.reshape(out_shape)
