import os
import shutil
import subprocess

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


def get_git_commit_number():
    if not os.path.exists('.git'):
        return '0000000'

    # `git` may not be installed at all (e.g. the rocm/pytorch base image, or a
    # slim build env). Presence of .git is not enough - without this the
    # subprocess raises FileNotFoundError and `pip install -e .` fails with an
    # opaque "metadata-generation-failed".
    if shutil.which('git') is None:
        return '0000000'

    # The repository may be mounted from the host (e.g. inside a container), in
    # which case git refuses to read it unless it is whitelisted.
    try:
        subprocess.run(
            ['git', 'config', '--global', '--add', 'safe.directory', os.path.abspath('.')],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False
        )
        cmd_out = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, check=False
        )
        return cmd_out.stdout.decode('utf-8').strip()[:7] or '0000000'
    except OSError:
        return '0000000'


def make_cuda_ext(name, module, sources):
    cuda_ext = CUDAExtension(
        name='%s.%s' % (module, name),
        sources=[os.path.join(*module.split('.'), src) for src in sources]
    )
    return cuda_ext


def write_version_to_file(version, target_file):
    with open(target_file, 'w') as f:
        print('__version__ = "%s"' % version, file=f)


if __name__ == '__main__':
    version = '0.6.0+%s' % get_git_commit_number()
    write_version_to_file(version, 'pcdet/version.py')

    # ROCm note: when PyTorch is built for HIP, `CUDAExtension` hipifies each
    # source automatically (`x.cu` -> `x.hip`, `x.cpp` -> `x_hip.cpp`) and
    # compiles it with hipcc for the local GPU architecture, so no extra step
    # is required here. The one naming pitfall is a CUDA kernel whose object
    # name would collide with its host `.cpp` after translation - that is why
    # `bev_pool_cuda.cu` was renamed to `bev_pool_kernel.cu`.

    setup(
        name='pcdet',
        version=version,
        description='OpenPCDet is a general codebase for 3D object detection from point cloud',
        install_requires=[
            'numpy',
            'llvmlite',
            'numba',
            'tensorboardX',
            'easydict',
            'pyyaml',
            'scikit-image',
            'tqdm',
            'SharedArray',
            # 'spconv',  # spconv has different names depending on the cuda version
        ],

        author='Shaoshuai Shi',
        author_email='shaoshuaics@gmail.com',
        license='Apache License 2.0',
        packages=find_packages(exclude=['tools', 'data', 'output']),
        cmdclass={
            'build_ext': BuildExtension,
        },
        ext_modules=[
            make_cuda_ext(
                name='iou3d_nms_cuda',
                module='pcdet.ops.iou3d_nms',
                sources=[
                    'src/iou3d_cpu.cpp',
                    'src/iou3d_nms_api.cpp',
                    'src/iou3d_nms.cpp',
                    'src/iou3d_nms_kernel.cu',
                ]
            ),
            make_cuda_ext(
                name='roiaware_pool3d_cuda',
                module='pcdet.ops.roiaware_pool3d',
                sources=[
                    'src/roiaware_pool3d.cpp',
                    'src/roiaware_pool3d_kernel.cu',
                ]
            ),
        ],
    )
