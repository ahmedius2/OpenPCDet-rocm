"""Numerical smoke test for the CUDA/HIP ops used by pcdet on ROCm.

Every compiled extension that the ROCm-supported models rely on is exercised and
compared against an independent PyTorch/NumPy (or reference CPU kernel)
implementation. This catches a broken hipify translation or an unsupported
device intrinsic immediately instead of silently producing wrong detections.

Usage:
    python tools/rocm_smoke_test.py [--device cuda:0]
"""
import argparse

import numpy as np
import torch


def _corners(boxes):
    """Corner points of [x, y, dx, dy, heading] boxes, (N, 4, 2), float64.

    Matches the convention of the CUDA kernel: the axis-aligned corners are
    rotated counter-clockwise around the box centre by `heading`.
    """
    boxes = boxes.double()
    c, s = torch.cos(boxes[:, 4]), torch.sin(boxes[:, 4])
    dx, dy = boxes[:, 2] / 2, boxes[:, 3] / 2
    base = torch.stack([
        torch.stack([-dx, -dy], dim=1),
        torch.stack([-dx, dy], dim=1),
        torch.stack([dx, dy], dim=1),
        torch.stack([dx, -dy], dim=1),
    ], dim=1)  # (N, 4, 2)
    x = base[:, :, 0] * c[:, None] - base[:, :, 1] * s[:, None] + boxes[:, 0:1]
    y = base[:, :, 0] * s[:, None] + base[:, :, 1] * c[:, None] + boxes[:, 1:2]
    return torch.stack([x, y], dim=2)


def _clip_area(poly, clip):
    """Area of convex polygon `poly` clipped by convex quadrilateral `clip`."""
    x, y = clip[:, 0], clip[:, 1]
    signed = (x * torch.roll(y, -1) - torch.roll(x, -1) * y).sum()
    sign = 1.0 if signed >= 0 else -1.0

    def side(pts, p1, p2):
        return ((p2[0] - p1[0]) * (pts[..., 1] - p1[1])
                - (p2[1] - p1[1]) * (pts[..., 0] - p1[0])) * sign

    out = poly
    for k in range(4):
        if out.shape[0] == 0:
            return 0.0
        p1, p2 = clip[k], clip[(k + 1) % 4]
        s = side(out, p1, p2)
        keep = s >= 0
        new_pts = []
        n = out.shape[0]
        for m in range(n):
            cur, nxt = out[m], out[(m + 1) % n]
            cur_ok, nxt_ok = bool(keep[m]), bool(keep[(m + 1) % n])
            if cur_ok:
                new_pts.append(cur)
            if cur_ok != nxt_ok:
                d1, d2 = s[m], s[(m + 1) % n]
                t = d1 / (d1 - d2)
                new_pts.append(cur + t * (nxt - cur))
        out = (torch.stack(new_pts) if new_pts
               else poly.new_zeros(0, 2, dtype=torch.float64))

    if out.shape[0] < 3:
        return 0.0
    x, y = out[:, 0], out[:, 1]
    return 0.5 * torch.abs((x * torch.roll(y, -1) - torch.roll(x, -1) * y).sum())


def rotated_bev_iou(boxes_a, boxes_b):
    """Reference rotated 2D IoU for [x, y, z, dx, dy, dz, heading] boxes."""
    a5 = boxes_a[:, [0, 1, 3, 4, 6]].double()
    b5 = boxes_b[:, [0, 1, 3, 4, 6]].double()
    ca, cb = _corners(a5), _corners(b5)
    area_a, area_b = a5[:, 2] * a5[:, 3], b5[:, 2] * b5[:, 3]
    inter = ca.new_zeros(a5.shape[0], b5.shape[0], dtype=torch.float64)
    for i in range(a5.shape[0]):
        for j in range(b5.shape[0]):
            inter[i, j] = _clip_area(ca[i], cb[j])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def reference_iou3d(boxes_a, boxes_b):
    """Reference 3D IoU: BEV intersection area times the height intersection."""
    a5 = boxes_a[:, [0, 1, 3, 4, 6]].double()
    b5 = boxes_b[:, [0, 1, 3, 4, 6]].double()
    ca, cb = _corners(a5), _corners(b5)
    inter_area = ca.new_zeros(a5.shape[0], b5.shape[0], dtype=torch.float64)
    for i in range(a5.shape[0]):
        for j in range(b5.shape[0]):
            inter_area[i, j] = _clip_area(ca[i], cb[j])

    za, dza = boxes_a[:, 2:3].double(), boxes_a[:, 5:6].double()
    zb, dzb = boxes_b[:, 2:3].double(), boxes_b[:, 5:6].double()
    inter_h = (torch.minimum(za + dza / 2, (zb + dzb / 2).t())
               - torch.maximum(za - dza / 2, (zb - dzb / 2).t())).clamp(min=0)
    inter = inter_area * inter_h
    vol_a = boxes_a[:, 3:4] * boxes_a[:, 4:5] * boxes_a[:, 5:6]
    vol_b = (boxes_b[:, 3:4] * boxes_b[:, 4:5] * boxes_b[:, 5:6]).t()
    return inter / (vol_a.double() + vol_b.double() - inter).clamp(min=1e-6)


def box_of_point(points, boxes):
    """Index of the first box containing each point (-1 for background).

    Mirrors `check_pt_in_box3d` in the CUDA kernel: the point is rotated into the
    box frame and compared against the box extent on all three axes.
    """
    local = points[:, None, :] - boxes[None, :, 0:3]
    cosa, sina = torch.cos(-boxes[:, 6]), torch.sin(-boxes[:, 6])
    lx = local[..., 0] * cosa[None, :] + local[..., 1] * (-sina[None, :])
    ly = local[..., 0] * sina[None, :] + local[..., 1] * cosa[None, :]
    in_box = (
        (lx.abs() <= boxes[None, :, 3] / 2 + 1e-5)
        & (ly.abs() <= boxes[None, :, 4] / 2 + 1e-5)
        & ((local[..., 2]).abs() <= boxes[None, :, 5] / 2 + 1e-5)
    )  # (N, M)
    index = torch.full((points.shape[0],), -1, dtype=torch.int64, device=boxes.device)
    for j in range(boxes.shape[0]):  # first matching box wins
        index[(index < 0) & in_box[:, j]] = j
    return index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--atol', type=float, default=1e-4)
    args = parser.parse_args()

    assert torch.cuda.is_available(), 'ROCm device is not available'
    device = torch.device(args.device)
    print('device :', torch.cuda.get_device_name(device))
    print('backend:', 'HIP %s' % torch.version.hip if torch.version.hip else 'CUDA %s' % torch.version.cuda)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    from pcdet.ops.pointnet2.pointnet2_stack import pointnet2_utils as stack_utils
    from pcdet.utils import scatter_utils, rotate_iou_cpu

    failures = []

    def check(name, got, ref, atol=None):
        atol = args.atol if atol is None else atol
        got = got.detach().float().cpu()
        ref = ref.detach().float().cpu()
        err = (got - ref).abs().max().item() if got.numel() else 0.0
        ok = got.shape == ref.shape and err <= atol
        print(f'  [{"ok " if ok else "BAD"}] {name:<44s} shape={tuple(got.shape)} max_err={err:.2e}')
        if not ok:
            failures.append(name)

    # ---------------------------------------------------------------- iou / nms
    print('\n[1] iou3d_nms + rotated NMS')
    num_a, num_b = 96, 80

    def random_boxes(n):
        return torch.cat([
            torch.rand(n, 3, device=device) * torch.tensor([20., 16., 1.0], device=device),
            torch.rand(n, 3, device=device) * torch.tensor([4., 2., 1.5], device=device) + 0.4,
            (torch.rand(n, 1, device=device) - 0.5) * 2.4,
        ], dim=1)

    boxes_a, boxes_b = random_boxes(num_a), random_boxes(num_b)
    iou_ref = rotated_bev_iou(boxes_a, boxes_b)
    # The kernels use float32 plus a 1e-2 corner margin, so tolerate ~1e-3.
    check('boxes_iou_bev vs torch ref', iou3d_nms_utils.boxes_iou_bev(boxes_a, boxes_b), iou_ref, atol=2e-3)
    check('boxes_bev_iou_cpu vs torch ref',
          iou3d_nms_utils.boxes_bev_iou_cpu(boxes_a.cpu(), boxes_b.cpu()), iou_ref, atol=2e-3)
    check('boxes_iou3d_gpu', iou3d_nms_utils.boxes_iou3d_gpu(boxes_a, boxes_b),
          reference_iou3d(boxes_a, boxes_b), atol=2e-3)
    check('boxes_aligned_iou3d_gpu',
          iou3d_nms_utils.boxes_aligned_iou3d_gpu(boxes_a, boxes_a).view(-1),
          reference_iou3d(boxes_a, boxes_a).diagonal(), atol=2e-3)
    pairs_b = random_boxes(num_a)
    check('paired_boxes_iou3d_gpu',
          iou3d_nms_utils.paired_boxes_iou3d_gpu(boxes_a, pairs_b),
          reference_iou3d(boxes_a, pairs_b).diagonal(), atol=2e-3)

    def brute_force_bev_iou(boxes):
        """Reference axis-aligned BEV IoU used by `nms_normal_gpu`."""
        b = boxes[:, [0, 1, 3, 4, 6]].double()
        iou = b.new_zeros(b.shape[0], b.shape[0], dtype=torch.float64)
        for i in range(b.shape[0]):
            left = torch.maximum(b[i, 0] - b[i, 2] / 2, b[:, 0] - b[:, 2] / 2)
            right = torch.minimum(b[i, 0] + b[i, 2] / 2, b[:, 0] + b[:, 2] / 2)
            top = torch.maximum(b[i, 1] - b[i, 3] / 2, b[:, 1] - b[:, 3] / 2)
            bottom = torch.minimum(b[i, 1] + b[i, 3] / 2, b[:, 1] + b[:, 3] / 2)
            inter = (right - left).clamp(min=0) * (bottom - top).clamp(min=0)
            sa, sb = b[i, 2] * b[i, 3], b[:, 2] * b[:, 3]
            iou[i] = inter / (sa + sb - inter).clamp(min=1e-8)
        return iou

    def greedy_nms(iou, thresh):
        keep, suppressed = [], torch.zeros(iou.shape[0], dtype=torch.bool, device=iou.device)
        for i in range(iou.shape[0]):
            if suppressed[i]:
                continue
            keep.append(i)
            suppressed |= iou[i] > thresh
        return torch.tensor(keep, device=iou.device)

    # `nms_gpu` returns the greedy order, so feed the boxes already sorted by
    # descending score and compare the resulting index set.
    scores = torch.rand(num_a, device=device)
    order = scores.sort(0, descending=True)[1]
    sorted_boxes = boxes_a[order].contiguous()
    sorted_scores = scores.sort(0, descending=True)[0]
    for thresh in (0.1, 0.5):
        keep, _ = iou3d_nms_utils.nms_gpu(sorted_boxes, sorted_scores, thresh)
        ref = greedy_nms(rotated_bev_iou(sorted_boxes, sorted_boxes), thresh)
        ok = torch.equal(order[keep].sort().values.cpu(), order[ref].sort().values.cpu())
        print(f'  [{"ok " if ok else "BAD"}] {"nms_gpu thresh=" + str(thresh):<44s} kept={keep.numel()}')
        if not ok:
            failures.append(f'nms_gpu({thresh})')

        keep, _ = iou3d_nms_utils.nms_normal_gpu(sorted_boxes, sorted_scores, thresh)
        ref = greedy_nms(brute_force_bev_iou(sorted_boxes), thresh)
        ok = torch.equal(order[keep].sort().values.cpu(), order[ref].sort().values.cpu())
        print(f'  [{"ok " if ok else "BAD"}] {"nms_normal_gpu thresh=" + str(thresh):<44s} kept={keep.numel()}')
        if not ok:
            failures.append(f'nms_normal_gpu({thresh})')

    # -------------------------------------------------------------- roiaware
    print('\n[2] roiaware_pool3d')
    num_rois, num_pts, channels = 6, 400, 8
    rois = torch.cat([
        torch.rand(num_rois, 3, device=device) * 6 - 3,
        torch.rand(num_rois, 3, device=device) * 4 + 1,
        (torch.rand(num_rois, 1, device=device) - 0.5) * 1.5,
    ], dim=1).contiguous()
    pts = (torch.rand(num_pts, 3, device=device) * 12 - 6).contiguous()
    pt_feats = torch.rand(num_pts, channels, device=device).contiguous()

    pg = roiaware_pool3d_utils.points_in_boxes_gpu(pts[None], rois[None])
    pc = roiaware_pool3d_utils.points_in_boxes_cpu(pts.cpu(), rois.cpu())  # (B, N)
    ref_box_of_pt = torch.full((num_pts,), -1, dtype=torch.int32, device=pc.device)
    for b in range(num_rois - 1, -1, -1):  # first match wins
        ref_box_of_pt[pc[b].bool()] = b
    check('points_in_boxes_gpu vs cpu kernel', pg[0].float(), ref_box_of_pt.float(), atol=0)

    # Average pooling with a single voxel is just the mean over points in the
    # box. `max_pts_each_voxel` caps the number of collected points (slot 0 is
    # reserved for the counter), so size it to fit every point.
    max_pts = num_pts + 1
    pool = roiaware_pool3d_utils.RoIAwarePool3d(out_size=1, max_pts_each_voxel=max_pts)
    pooled = pool(rois, pts, pt_feats, pool_method='avg').view(num_rois, channels)
    mask = pc.bool()
    ref_mean = torch.stack([
        pt_feats.cpu()[mask[b]].mean(dim=0) if mask[b].any() else torch.zeros(channels, dtype=pt_feats.dtype)
        for b in range(num_rois)
    ])
    check('roiaware_pool3d avg', pooled, ref_mean, atol=1e-5)

    # Gradient must land on the contributing points only.
    feats_g = pt_feats.clone().requires_grad_(True)
    out = roiaware_pool3d_utils.RoIAwarePool3d(out_size=1, max_pts_each_voxel=max_pts)(
        rois, pts, feats_g, pool_method='avg')
    w = torch.randn_like(out)
    (out * w).sum().backward()
    ref_grad = torch.zeros_like(pt_feats)
    counts = mask.sum(dim=1).clamp(min=1).to(pt_feats.dtype)
    for b in range(num_rois):
        p = roiaware_pool3d_utils.points_in_boxes_gpu(pts[None], rois[b:b + 1][None])[0]
        ref_grad[p == 0] += w[b].reshape(-1) / counts[b]
    check('roiaware_pool3d backward', feats_g.grad, ref_grad, atol=1e-5)

    # ------------------------------------------------------- pointnet2 (stack)
    print('\n[3] pointnet2 stack (MPPNet RoI-grid pooling)')
    C = 3
    cnt = torch.tensor([300, 300], device=device).int()
    s_xyz = torch.rand(600, 3, device=device).contiguous() * 10
    s_feats = torch.rand(600, C, device=device).contiguous()
    q_cnt = torch.tensor([64, 64], device=device).int()
    q_xyz = torch.rand(128, 3, device=device).contiguous() * 10

    sidx, empty_ball = stack_utils.ball_query(2.0, 16, s_xyz, cnt.int(), q_xyz, q_cnt.int())
    assert sidx.shape == (128, 16)
    for i in range(0, 128, 13):
        b = i // 64
        start = 0 if b == 0 else 300
        d = ((s_xyz[start:start + 300] - q_xyz[i]) ** 2).sum(dim=1)
        inside = (d < 4.0).nonzero(as_tuple=False).flatten()[:16]
        assert torch.equal(sidx[i].unique().sort().values, inside.sort().values), 'stack ball_query mismatch'
    print('  [ok ] stack ball_query')

    g = stack_utils.grouping_operation(s_feats, cnt.int(), sidx, q_cnt.int())
    assert g.shape == (128, C, 16)
    # Stack indices are local to each batch element; add the batch offset.
    global_idx = sidx.clone()
    global_idx[64:] += int(cnt[0])
    for i in (0, 37, 64, 100):
        assert torch.equal(g[i], s_feats[global_idx[i]].t()), 'stack group_points mismatch'
    print('  [ok ] stack group_points')

    t_idx = torch.randint(0, 600, (128, 3), device=device).int().contiguous()
    t_w = torch.rand(128, 3, device=device).contiguous()
    t_w = t_w / t_w.sum(dim=1, keepdim=True)
    t_out = stack_utils.three_interpolate(s_feats, t_idx, t_w)
    check('stack three_interpolate', t_out, (s_feats[t_idx] * t_w[:, :, None]).sum(dim=1))

    nn_dist, nn_idx = stack_utils.three_nn(q_xyz, q_cnt.int(), s_xyz, cnt.int())
    # Each query only sees the support points of its own batch element.
    ref_d = torch.zeros(128, 3, dtype=torch.float64)
    for b in range(2):
        qs = slice(b * 64, (b + 1) * 64)
        ss = slice(b * 300, (b + 1) * 300)
        ref_d[qs] = torch.cdist(q_xyz[qs].double(), s_xyz[ss].double()).sort(dim=1).values[:, :3]
    check('stack three_nn dist', nn_dist, ref_d, atol=1e-4)

    # ------------------------------------------------- scatter_utils fallback
    print('\n[4] scatter_utils (torch_scatter replacement)')
    n, ngroups = 1000, 64
    idx = torch.randint(0, ngroups, (n,), device=device)
    src = torch.randn(n, 16, device=device)

    def ref_mean(src, idx):
        out = torch.zeros(ngroups, src.shape[1], device=src.device)
        cnt = torch.zeros(ngroups, device=src.device)
        out.index_add_(0, idx, src)
        cnt.index_add_(0, idx, torch.ones(n, device=src.device))
        return out / cnt.clamp(min=1)[:, None]

    def ref_max(src, idx):
        out = torch.full((ngroups, src.shape[1]), -float('inf'), device=src.device)
        return out.scatter_reduce(0, idx[:, None].expand_as(src), src, reduce='amax')

    check('scatter_mean', scatter_utils.scatter_mean(src, idx, dim_size=ngroups),
          ref_mean(src, idx), atol=1e-5)
    m, a = scatter_utils.scatter_max(src, idx, dim_size=ngroups)
    check('scatter_max', m, ref_max(src, idx), atol=0)
    row = torch.arange(src.shape[1], device=device)[None, :].expand(ngroups, src.shape[1])
    assert bool(torch.all(src[a, row] == m)), 'scatter_max argmax is not maximal'
    print('  [ok ] scatter_max argmax valid')

    # ------------------------------- rotate_iou CPU kernel (KITTI / ONCE eval)
    print('\n[5] rotate_iou CPU kernel (KITTI / ONCE evaluation)')
    # A box against itself must give exactly 1; that is the strongest cheap
    # invariant and it catches corner/rotation/area mistakes. The full accuracy
    # check against an independent reference lives in rocm_test_rotate_iou.py.
    ro_boxes = torch.cat([
        torch.rand(num_a, 2, device=device) * 20,
        torch.rand(num_a, 2, device=device) * 4 + 0.5,
        (torch.rand(num_a, 1, device=device) - 0.5) * 3,
    ], dim=1).float()
    self_iou = rotate_iou_cpu.rotate_iou_gpu_eval(
        ro_boxes.cpu().numpy(), ro_boxes.cpu().numpy(), -1)
    err = np.abs(np.diag(self_iou) - 1.0).max()
    print(f'  [{"ok " if err < 1e-4 else "BAD"}] self-IoU == 1                    max_err={err:.2e}')
    if err >= 1e-4:
        failures.append('rotate_iou self-IoU')

    # A box fully inside another: intersection == its own area.
    outer = np.array([[0., 0., 4., 4., 0.]], np.float32)
    inner = np.array([[0., 0., 2., 2., 0.]], np.float32)
    inter = rotate_iou_cpu.rotate_iou_gpu_eval(outer, inner, 2)[0, 0]
    ok = abs(inter - 4.0) < 1e-4
    print(f'  [{"ok " if ok else "BAD"}] contained box intersection == 4.0  got={inter:.4f}')
    if not ok:
        failures.append('rotate_iou containment')

    print()
    if failures:
        raise SystemExit('FAILED: ' + ', '.join(failures))
    print('All ROCm op smoke tests passed.')


if __name__ == '__main__':
    main()
