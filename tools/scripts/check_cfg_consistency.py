"""Static consistency checks for a model config.

These catch mistakes that otherwise fail *silently* - a wrong feature-map stride
degrades AP without an error, a grid dimension of 0 breaks anything that divides
by it - by comparing the config against what the code actually does.

Two classes of check:

  static   from the YAML alone: registry names exist, grid dimensions are sane,
           voxel size divides the point-cloud range exactly.
  dynamic  builds the real VFE/backbone (no weights needed) and compares the
           *measured* output stride against TARGET_ASSIGNER_CONFIG.FEATURE_MAP_STRIDE.

The dynamic check is the important one: deriving the stride by reading the config
is what produced a wrong value (2 instead of 8) in this repo once already.

Usage:
    python tools/scripts/check_cfg_consistency.py [--cfg FILE] [--all] [--device cpu|cuda:0]

With no arguments it checks cfgs/kitti_models/pillarnet.yaml and
cfgs/kitti_models/pointpillar.yaml. `--all` walks every kitti_models config that
this fork supports.

Exit code is non-zero if any check fails, so this can gate a CI job.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from easydict import EasyDict

from pcdet.config import cfg_from_yaml_file


# --------------------------------------------------------------------------- utils
class Report:
    def __init__(self, cfg_path):
        self.cfg_path = cfg_path
        self.failures = []
        self.warnings = []

    def ok(self, name, detail=''):
        print(f'  [ok ] {name:<52s} {detail}')

    def fail(self, name, detail=''):
        print(f'  [BAD] {name:<52s} {detail}')
        self.failures.append(name)

    def warn(self, name, detail=''):
        print(f'  [warn] {name:<52s} {detail}')
        self.warnings.append(name)

    def expect(self, cond, name, detail=''):
        if cond:
            self.ok(name, detail)
        else:
            self.fail(name, detail)
        return cond


def voxel_and_grid(cfg):
    """VOXEL_SIZE and the derived (W, H, D) for the voxel transform stage."""
    proc = cfg.DATA_CONFIG.DATA_PROCESSOR
    stage = None
    for p in proc:
        if p.NAME in ('transform_points_to_voxels',
                      'transform_points_to_voxels_placeholder'):
            stage = p
            break
    if stage is None:
        return None, None, None
    pcr = np.array(cfg.DATA_CONFIG.POINT_CLOUD_RANGE, dtype=np.float64)
    vs = np.array(stage.VOXEL_SIZE, dtype=np.float64)
    grid = np.round((pcr[3:6] - pcr[0:3]) / vs).astype(np.int64)
    return stage, vs, (int(grid[0]), int(grid[1]), int(grid[2]))


# ------------------------------------------------------------------- static checks
def check_registries(cfg, rep):
    """Every NAME referenced must exist in its registry."""
    from pcdet.models import detectors, backbones_3d, backbones_2d, dense_heads
    from pcdet.models.backbones_3d import vfe
    from pcdet.models.backbones_2d import map_to_bev

    checks = [
        ('MODEL.NAME', cfg.MODEL.get('NAME'), detectors.__all__, 'detector'),
        ('MODEL.VFE.NAME', cfg.MODEL.get('VFE', {}).get('NAME'), vfe.__all__, 'vfe'),
        ('MODEL.BACKBONE_3D.NAME', cfg.MODEL.get('BACKBONE_3D', {}).get('NAME'),
         backbones_3d.__all__, 'backbone_3d'),
        ('MODEL.BACKBONE_2D.NAME', cfg.MODEL.get('BACKBONE_2D', {}).get('NAME'),
         backbones_2d.__all__, 'backbone_2d'),
        ('MODEL.MAP_TO_BEV.NAME', cfg.MODEL.get('MAP_TO_BEV', {}).get('NAME'),
         map_to_bev.__all__, 'map_to_bev'),
        ('MODEL.DENSE_HEAD.NAME', cfg.MODEL.get('DENSE_HEAD', {}).get('NAME'),
         dense_heads.__all__, 'dense_head'),
    ]
    for label, name, registry, _kind in checks:
        if name is None:
            continue          # optional stage
        rep.expect(name in registry, label,
                   f'{name!r}' + ('' if name in registry else
                                  f' NOT in registry (have {sorted(registry)})'))


def check_grid(cfg, rep):
    """Grid dimensions must be positive and (for the 2D feature net) /16 friendly."""
    stage, vs, grid = voxel_and_grid(cfg)
    if stage is None:
        rep.warn('grid', 'no voxel transform stage found')
        return
    W, H, D = grid
    rep.expect(min(W, H, D) > 0, 'grid dims positive',
               f'(W,H,D)=({W},{H},{D}) voxel={list(vs)}')

    # A zero/negative dimension is a latent divide-by-zero: it comes from
    # rounding (range / voxel) down, e.g. z range 4 m with a 8 m voxel.
    for name, dim, span, v in (('W', W, cfg.DATA_CONFIG.POINT_CLOUD_RANGE[3] - cfg.DATA_CONFIG.POINT_CLOUD_RANGE[0], vs[0]),
                               ('H', H, cfg.DATA_CONFIG.POINT_CLOUD_RANGE[4] - cfg.DATA_CONFIG.POINT_CLOUD_RANGE[1], vs[1]),
                               ('D', D, cfg.DATA_CONFIG.POINT_CLOUD_RANGE[5] - cfg.DATA_CONFIG.POINT_CLOUD_RANGE[2], vs[2])):
        if dim == 0:
            rep.fail(f'grid {name} != 0',
                     f'span {span} / voxel {v} rounds to 0')
        elif abs(span / v - dim) > 1e-6:
            rep.fail(f'grid {name} exact', f'span {span} / voxel {v} = {span/v:.3f}, not {dim}')

    # Pillar backbones emit stride 8 then 16; a 16-stride feature map must still
    # have at least one cell, and the padding in the strided convs expects even
    # sizes at each stage. Flag odd dims rather than failing - the net still runs.
    for stride in (2, 4, 8, 16):
        w, h = W // stride, H // stride
        if w < 1 or h < 1:
            rep.fail(f'feature map at stride {stride} non-empty', f'{w}x{h}')
        elif (w % 2) or (h % 2):
            rep.warn(f'feature map at stride {stride} even', f'{w}x{h} (odd)')

    rep.ok('grid multiples of 16',
           f'W={W} ({W/16:.2f}x16)  H={H} ({H/16:.2f}x16)  '
           f'{"ok" if W % 16 == 0 and H % 16 == 0 else "not exact (fine, but check padding)"}')


def check_center_head(cfg, rep):
    """CenterHead needs its own nested POST_PROCESSING block."""
    head = cfg.MODEL.get('DENSE_HEAD', {})
    if head.get('NAME') != 'CenterHead':
        return
    rep.expect(head.get('POST_PROCESSING') is not None,
               'CenterHead has DENSE_HEAD.POST_PROCESSING',
               'required by generate_predicted_boxes(); missing -> AttributeError at eval')
    rep.expect(head.get('CLASS_NAMES_EACH_HEAD') is not None,
               'CenterHead has CLASS_NAMES_EACH_HEAD')
    if head.get('CLASS_NAMES_EACH_HEAD') is not None:
        flat = [c for grp in head.CLASS_NAMES_EACH_HEAD for c in grp]
        rep.expect(sorted(flat) == sorted(cfg.CLASS_NAMES),
                   'CenterHead covers every CLASS_NAMES entry',
                   f'heads={flat} vs CLASS_NAMES={list(cfg.CLASS_NAMES)}')


# ------------------------------------------------------------------ dynamic check
def check_measured_stride(cfg, rep, device):
    """Build the VFE + backbones on a toy input and measure the real stride."""
    head = cfg.MODEL.get('DENSE_HEAD', {})
    tac = head.get('TARGET_ASSIGNER_CONFIG')
    if tac is None or tac.get('FEATURE_MAP_STRIDE') is None:
        rep.warn('FEATURE_MAP_STRIDE', 'no TARGET_ASSIGNER_CONFIG to compare against')
        return
    claimed = int(tac.FEATURE_MAP_STRIDE)

    stage, vs, grid = voxel_and_grid(cfg)
    if grid is None or min(grid) <= 0:
        rep.warn('measured stride', 'skipped: grid is unusable')
        return

    try:
        import torch
        import pcdet.models.backbones_3d as _bb3d_pkg
        import pcdet.models.backbones_2d as _bb2d_pkg
        from pcdet.models.backbones_3d import vfe as vfe_reg
    except Exception as exc:                                  # noqa: BLE001
        rep.warn('measured stride', f'skipped: import failed ({exc})')
        return

    dev = torch.device(device)
    if dev.type == 'cpu' and cfg.MODEL.get('BACKBONE_3D') is not None:
        # spconv-triton raises "implicit gemm only support gpu tensors" on CPU;
        # there is no CPU fallback worth faking, so skip rather than fail.
        rep.warn('measured stride', 'skipped: needs a GPU (--device cuda:0)')
        return
    pcr = np.array(cfg.DATA_CONFIG.POINT_CLOUD_RANGE, dtype=np.float64)
    class_names = list(cfg.CLASS_NAMES)

    try:
        # 2D-pillar models: VFE -> sparse backbone -> BEV
        mcfg = cfg.MODEL
        num_feats = 4
        vfe = None
        if mcfg.get('VFE') is not None:
            vfe = vfe_reg.__all__[mcfg.VFE.NAME](
                model_cfg=mcfg.VFE, num_point_features=num_feats,
                voxel_size=vs, grid_size=np.array(grid),
                point_cloud_range=pcr).to(dev).eval()
        if mcfg.get('BACKBONE_3D') is None:
            rep.warn('measured stride', 'skipped: no BACKBONE_3D (not a sparse model)')
            return
        bb3d = _bb3d_pkg.__all__[mcfg.BACKBONE_3D.NAME](
            model_cfg=mcfg.BACKBONE_3D, input_channels=32,
            grid_size=np.array(grid), voxel_size=vs,
            point_cloud_range=pcr).to(dev).eval()

        W, H, D = grid
        R = 4000
        rng = torch.Generator(device=dev).manual_seed(0)
        flat = torch.randperm(H * W, generator=rng, device=dev)[:R]
        coords = torch.zeros(R, 3, dtype=torch.int32, device=dev)
        coords[:, 1] = (flat // W).int()
        coords[:, 2] = (flat % W).int()
        feats = torch.randn(R, 32, generator=rng, device=dev)

        with torch.no_grad():
            b = bb3d({'pillar_features': feats, 'pillar_coords': coords, 'batch_size': 1})
            shape = b['multi_scale_2d_features']['x_conv4'].shape
        # x_conv4 is dense: (N, C, h, w); w corresponds to grid W
        w_out = shape[-1]
        measured = W / w_out

        if mcfg.get('BACKBONE_2D') is not None:
            bb2d = _bb2d_pkg.__all__[mcfg.BACKBONE_2D.NAME](
                model_cfg=mcfg.BACKBONE_2D).to(dev).eval()
            with torch.no_grad():
                b = bb2d(b)
            out_w = b['spatial_features_2d'].shape[-1]
            measured = W / out_w

        rep.expect(abs(measured - claimed) < 1e-6,
                   'FEATURE_MAP_STRIDE matches the measured feature',
                   f'config says {claimed}, backbone outputs stride {measured:.0f}')
    except Exception as exc:                                  # noqa: BLE001
        rep.fail('measured stride', f'could not measure: {type(exc).__name__}: {exc}')


def torch_available_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:                                         # noqa: BLE001
        return False


# ------------------------------------------------------------------------- driver
def check_one(path, device, dynamic):
    print(f'\n=== {path}')
    cfg = EasyDict()
    try:
        cfg_from_yaml_file(path, cfg)
    except Exception as exc:                                  # noqa: BLE001
        print(f'  [BAD] could not load config: {exc}')
        return ['load']

    rep = Report(path)
    check_registries(cfg, rep)
    check_grid(cfg, rep)
    check_center_head(cfg, rep)
    if dynamic:
        check_measured_stride(cfg, rep, device)
    if rep.warnings:
        print(f'  ({len(rep.warnings)} warning(s))')
    return rep.failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', action='append', default=None,
                        help='config to check (repeatable)')
    parser.add_argument('--all', action='store_true',
                        help='check every kitti_models config this fork supports')
    parser.add_argument('--device', default=None,
                        help="device for the dynamic stride check; defaults to cuda:0 "
                             "when available, else cpu (spconv-triton needs a GPU, so "
                             "the dynamic check is skipped on cpu)")
    parser.add_argument('--static-only', action='store_true',
                        help='skip building models (no torch needed beyond import)')
    args = parser.parse_args()

    # cfgs/ lives in tools/, which is one level up from tools/scripts/.
    # _BASE_CONFIG_ entries are relative to tools/ (e.g.
    # 'cfgs/dataset_configs/kitti_dataset.yaml'), so resolve configs from there
    # regardless of the caller's cwd.
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(here)
    if args.all:
        targets = sorted(glob.glob(os.path.join(here, 'cfgs/kitti_models/*.yaml')))
    elif args.cfg:
        targets = args.cfg
    else:
        targets = [os.path.join(here, 'cfgs/kitti_models/pillarnet.yaml'),
                   os.path.join(here, 'cfgs/kitti_models/pointpillar.yaml')]

    device = args.device
    if device is None:
        device = 'cuda:0' if torch_available_cuda() else 'cpu'

    total = 0
    for t in targets:
        total += len(check_one(t, device, dynamic=not args.static_only))

    print()
    if total:
        sys.exit(f'{total} config check(s) FAILED')
    print('All config consistency checks passed.')


if __name__ == '__main__':
    main()
