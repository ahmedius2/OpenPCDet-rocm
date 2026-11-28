"""Compiled CUDA/HIP ops used by the models.

The extension modules under this package are built from the ``*.cu`` / ``*.cpp``
sources by ``setup.py``; a fresh clone has no ``.so`` files yet, so importing any
of them raises ``ImportError`` until you build. Rather than let that surface as a
bare "No module named 'pcdet.ops.iou3d_nms_cuda'", the check below explains what
to run.

This is a cheap stat() on three files, done once at import.
"""
import os as _os

_REQUIRED = (
    ('iou3d_nms', 'iou3d_nms_cuda'),
    ('roiaware_pool3d', 'roiaware_pool3d_cuda'),
    ('pointnet2/pointnet2_stack', 'pointnet2_stack_cuda'),
)

_here = _os.path.dirname(_os.path.abspath(__file__))


def _is_built(sub, name):
    d = _os.path.join(_here, sub)
    try:
        return any(f.startswith(name + '.') and f.endswith('.so')
                   for f in _os.listdir(d))
    except OSError:
        return False


_missing = [name for sub, name in _REQUIRED if not _is_built(sub, name)]


def _check_built():
    if not _missing:
        return
    raise ImportError(
        'The pcdet CUDA/HIP ops have not been compiled.\n'
        'Missing extension modules: %s\n\n'
        'Build them first (from the repository root):\n'
        '    PYTORCH_ROCM_ARCH=<your gfx arch> python setup.py build_ext --inplace\n'
        'then install:\n'
        '    pip install -e . --no-build-isolation --no-deps\n\n'
        'Find your GPU architecture with `rocminfo | grep gfx` (e.g. gfx1201 for\n'
        'an RX 9070 XT). See docs/INSTALL_ROCM.md for details.'
        % ', '.join(_missing)
    )


_check_built()
del _check_built
