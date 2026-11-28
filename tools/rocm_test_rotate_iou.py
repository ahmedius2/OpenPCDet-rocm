"""Verify the numba CPU rotated-IoU kernel and benchmark it.

Checks:
  1. self-IoU is exactly 1 for random boxes (catches corner/rotation errors);
  2. results match a robust convex-polygon intersector (angles-sort + fan area,
     independent of the kernel's segment-intersection logic);
  3. hand-computed cases (axis-aligned overlap, 90-degree rotation);
  4. timing on a realistic KITTI eval workload.

Note: an earlier version of this test used a Sutherland-Hodgman clipper as the
reference, which is wrong for these corner orderings (it disagreed with shapely
on ~1% of heavily-overlapping pairs). The kernel was verified separately against
shapely on those cases; the reference below is a convex-polygon intersector that
matches shapely.
"""
import time

import numpy as np
import torch

from pcdet.utils.rotate_iou_cpu import rotate_iou_gpu_eval


def ref_corners(b):
    """Corners of [x, y, dx, dy, angle], same convention as the kernel."""
    b = np.asarray(b, dtype=np.float64)
    c, s = np.cos(b[:, 4]), np.sin(b[:, 4])
    dx, dy = b[:, 2] / 2, b[:, 3] / 2
    base = np.stack([
        np.stack([-dx, -dy], 1), np.stack([-dx, dy], 1),
        np.stack([dx, dy], 1), np.stack([dx, -dy], 1)], 1)
    x = base[:, :, 0] * c[:, None] + base[:, :, 1] * s[:, None] + b[:, 0:1]
    y = -base[:, :, 0] * s[:, None] + base[:, :, 1] * c[:, None] + b[:, 1:2]
    return np.stack([x, y], 2)


def _poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _ccw(poly):
    """Return the polygon with counter-clockwise winding."""
    x, y = poly[:, 0], poly[:, 1]
    signed = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    return poly if signed >= 0 else poly[::-1]


def _convex_intersection_area(p, q):
    """Area of the intersection of two convex quads.

    Collects the vertices of each polygon that lie inside the other plus all
    edge-edge crossing points, then orders them around the centroid and uses the
    shoelace formula. This is independent of the kernel's own algorithm.
    """
    p, q = _ccw(p), _ccw(q)

    def inside(pt, poly):
        for k in range(len(poly)):
            a, b = poly[k], poly[(k + 1) % len(poly)]
            if ((b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])) < -1e-12:
                return False
        return True

    pts = [v for v in p if inside(v, q)] + [v for v in q if inside(v, p)]

    for i in range(len(p)):
        a1, a2 = p[i], p[(i + 1) % len(p)]
        for j in range(len(q)):
            b1, b2 = q[j], q[(j + 1) % len(q)]
            d1 = np.array([a2[0] - a1[0], a2[1] - a1[1]])
            d2 = np.array([b2[0] - b1[0], b2[1] - b1[1]])
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-12:
                continue
            t = ((b1[0] - a1[0]) * d2[1] - (b1[1] - a1[1]) * d2[0]) / den
            u = ((b1[0] - a1[0]) * d1[1] - (b1[1] - a1[1]) * d1[0]) / den
            if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
                pts.append(a1 + t * d1)

    if len(pts) < 3:
        return 0.0
    pts = np.array(pts)
    ctr = pts.mean(0)
    order = np.argsort(np.arctan2(pts[:, 1] - ctr[1], pts[:, 0] - ctr[0]))
    return _poly_area(pts[order])


def ref_iou(boxes, qboxes, criterion=-1):
    cb, cq = ref_corners(boxes), ref_corners(qboxes)
    a1 = boxes[:, 2] * boxes[:, 3]
    a2 = qboxes[:, 2] * qboxes[:, 3]
    inter = np.zeros((len(boxes), len(qboxes)), dtype=np.float64)
    for i in range(len(boxes)):
        for j in range(len(qboxes)):
            inter[i, j] = _convex_intersection_area(cb[i], cq[j])
    if criterion == -1:
        return inter / (a1[:, None] + a2[None, :] - inter)
    if criterion == 0:
        return inter / a1[:, None]
    if criterion == 1:
        return inter / a2[None, :]
    return inter


def main():
    rng = np.random.default_rng(0)
    n = 60
    boxes = np.stack([
        rng.uniform(0, 40, n), rng.uniform(-20, 20, n),
        rng.uniform(0.5, 4.5, n), rng.uniform(0.5, 2.0, n),
        rng.uniform(-np.pi, np.pi, n)], 1).astype(np.float32)
    qboxes = np.stack([
        rng.uniform(0, 40, n), rng.uniform(-20, 20, n),
        rng.uniform(0.5, 4.5, n), rng.uniform(0.5, 2.0, n),
        rng.uniform(-np.pi, np.pi, n)], 1).astype(np.float32)

    print('[1] self-IoU must be exactly 1')
    self_iou = rotate_iou_gpu_eval(boxes, boxes, -1)
    err = np.abs(np.diag(self_iou) - 1.0).max()
    print(f'  max |diag - 1| = {err:.2e}')
    assert err < 1e-5, err

    print('[2] vs independent reference clipper')
    for crit in (-1, 0, 1, 2):
        got = rotate_iou_gpu_eval(boxes, qboxes, crit)
        ref = ref_iou(boxes, qboxes, crit)
        e = np.abs(got - ref).max()
        print(f'  criterion={crit:2d}: max_abs_err={e:.2e}')
        assert e < 5e-3, (crit, e)

    print('[3] hand-computed cases')
    a = np.array([[0., 0., 2., 2., 0.]], np.float32)
    b = np.array([[1., 0., 2., 2., 0.]], np.float32)
    got = rotate_iou_gpu_eval(a, b, -1)[0, 0]
    print(f'  2x2 squares offset by 1: iou={got:.6f} (expect 0.333333)')
    assert abs(got - 1 / 3) < 1e-5
    c = np.array([[0., 0., 2., 4., np.pi / 2]], np.float32)
    got = rotate_iou_gpu_eval(c, c, -1)[0, 0]
    print(f'  90-degree rotation self: iou={got:.6f} (expect 1.0)')
    assert abs(got - 1.0) < 1e-5
    got = rotate_iou_gpu_eval(a, b, 2)[0, 0]
    print(f'  intersection area: {got:.6f} (expect 2.0)')
    assert abs(got - 2.0) < 1e-5

    print('[4] timing on a realistic eval workload')
    # KITTI: ~130 detections vs ~10 gt per frame, 3769 frames, 3 metric passes.
    det = np.concatenate([
        rng.uniform(0, 60, (130, 1)), rng.uniform(-20, 20, (130, 1)),
        rng.uniform(0.5, 4.5, (130, 1)), rng.uniform(0.5, 2.0, (130, 1)),
        rng.uniform(-np.pi, np.pi, (130, 1))], 1).astype(np.float32)
    gt = det[:10]
    rotate_iou_gpu_eval(det, gt, -1)  # warm up (compilation)
    iters = 500
    t = time.time()
    for _ in range(iters):
        rotate_iou_gpu_eval(det, gt, -1)
    per_frame = (time.time() - t) / iters * 1000
    total = per_frame * 3769 * 3 / 1000
    print(f'  {per_frame:.3f} ms per frame -> ~{total:.0f}s for 3769 frames x 3 passes')

    print('\nall rotated-IoU checks passed')


if __name__ == '__main__':
    main()
