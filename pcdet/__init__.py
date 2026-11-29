import os
import subprocess
from pathlib import Path

from .version import __version__

__all__ = [
    '__version__'
]

# spconv-triton (used by PillarNet) autotunes its sparse-convolution kernels from
# a candidate list that includes three configurations which abort LLVM codegen on
# AMD GPUs (gfx1201 and likely other RDNA/CDNA cards). The abort is a hard
# SIGABRT inside the compiler, so it cannot be caught - it kills the process.
#
# The repo ships a patch adding SPCONV_DW_SAFE, which selects only the
# configurations that compile. Setting it here means no user has to know about
# it: importing pcdet is enough, whether they run training, evaluation or just
# `import pcdet.models`. It must happen before triton compiles a kernel, and
# spconv_triton reads this variable when its autotuners are constructed (at
# import), so module import is the right place.
#
# Harmless when spconv-triton is absent or unpatched: it is simply an unused
# variable. See docs/SPCONV_TRITON_AMD_PATCH.md.
os.environ.setdefault('SPCONV_DW_SAFE', '1')


def get_git_commit_number():
    if not (Path(__file__).parent / '../.git').exists():
        return '0000000'

    cmd_out = subprocess.run(['git', 'rev-parse', 'HEAD'], stdout=subprocess.PIPE)
    git_commit_number = cmd_out.stdout.decode('utf-8')[:7]
    return git_commit_number


script_version = get_git_commit_number()


if script_version not in __version__:
    __version__ = __version__ + '+py%s' % script_version
