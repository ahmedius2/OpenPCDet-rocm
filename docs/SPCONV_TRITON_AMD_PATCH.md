import torch

# PillarNet on ROCm: spconv-triton and the AMD fp32 crash

## The problem

PillarNet is the only model in this fork that needs sparse convolution. spconv
has no ROCm support, so `pcdet/utils/spconv_utils.py` resolves it to
[spconv-triton](https://github.com/L-Reichardt/spconv-triton), which implements
the same API in Triton.

In pure fp32 on gfx1201 (RX 9070 XT), sparse convolution aborts the process:

```
python3: /__w/triton/triton/llvm-project/llvm/lib/CodeGen/LiveIntervalUnion.cpp:68:
void llvm::LiveIntervalUnion::extract(const LiveInterval &, const LiveRange &):
Assertion `SegPos.value() == &VirtReg && "Inconsistent LiveInterval"' failed.
```

It only happens at `C >= 64`, which made it look like a channel-count limit.
It is not: `C=48` works, `C=64` crashes, `C=96` works, `C=128` crashes.

## The cause

The crash happens while Triton *compiles* the weight-gradient kernel for one of
its autotune candidates. Three of them break LLVM's register allocator:

| `BLOCK_P, BLOCK_K, BLOCK_C, warps, stages` |
|---|
| `256, 64, 64, 8, 3` |
| `128, 32, 32, 4, 6` |
| `128, 128, 64, 8, 3` |

Because autotuning tries every candidate, any layer whose shape selects one of
these dies. Which candidates are viable depends on the channel count, which is
why the failure looked channel-dependent.

The kernel bodies themselves are fine — the remaining candidates compile and run
correctly.

## How it was verified

Initially this was misdiagnosed. `configs=_dweight_configs()` is evaluated when
the `@triton.autotune` decorator runs *at import time*, so monkeypatching
`_dweight_configs` at runtime has no effect and a "single config" retest still
crashed — which wrongly suggested the kernel body was at fault.

The fix for the investigation was to add an environment override inside
`_dweight_configs` itself, rebuild from source, and test each candidate in a
separate process:

```python
# in spconv_triton/pytorch/_impl/gemm.py
def _dweight_configs():
    import os as _os
    _ov = _os.environ.get('SPCONV_DW_CONFIG')      # "P,K,C,warps,stages"
    ...
```

With `SPCONV_DW_CONFIG` pinned, 3 of 16 candidates crashed and 13 passed. With
only the 13 passing candidates, fp32 works at **every** channel width.

## Applying the patch

`docker/spconv_triton_amd.patch` adds:

- `SPCONV_DW_SAFE=1`: use the 13-config list that compiles on this backend.
  Emits a `RuntimeWarning` so the restriction is never silent.
- `SPCONV_DW_CONFIG="P,K,C,warps,stages"`: pin one candidate, for bisecting a
  future crash.

Both are opt-in; default behaviour is unchanged.

```shell
docker/spconv_triton_install_rocm.sh
export SPCONV_DW_SAFE=1
```

The installed PyPI wheel does **not** contain this, so it must be built from
source.

## Consequences for training

| | fp32 + `SPCONV_DW_SAFE=1` | bf16 (no patch) |
|---|---|---|
| works? | yes, every channel width | yes |
| needs the patch | yes | no |
| numerical risk | none | the run hit a NaN at epoch 54 |

bf16 was the workaround before the patch: its weight gradients do not overflow
where fp16's did, but it has no `GradScaler` equivalent to catch a bad step, and
one non-finite batch silently poisoned every parameter. fp32 with the safe list
avoids that class of problem entirely, so it is the recommended path for
PillarNet here.

Measured on the RX 9070 XT, PillarNet, batch 8, fp32:

- peak VRAM 7.9 GB allocated / 8.6 GB reserved (of 17.1 GB)
- ~0.62 s per training step

`--skip_nonfinite_grad` is still worth passing as a safety net regardless of
dtype.

## If upstream fixes this

Check whether the three configs above compile with a newer triton or
spconv-triton; if so `SPCONV_DW_SAFE` can be dropped and the default autotune
list restores a slightly wider search. The crash is in LLVM's register
allocator, so a triton bump is the likely fix rather than anything in
spconv-triton.
