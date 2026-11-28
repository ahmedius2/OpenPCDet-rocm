"""Rotated-box IoU for the KITTI / ONCE evaluators, on CPU via numba.

The upstream code (`kitti_object_eval_python.rotate_iou` and
`once_eval.iou_utils`) implements this as a `numba.cuda` kernel, which cannot run
on ROCm. There used to be a pure-Python NumPy fallback here, but it was a
double loop calling a Python polygon-clipper per box pair, which made evaluation
extremely slow (~10^8 interpreter-level operations for a full KITTI val pass).

This module is a faithful port of the original CUDA algorithm to a **numba CPU
kernel** (`@njit(parallel=True)` with `prange`). The geometry is identical to the
GPU version:

* corners are generated clockwise and rotated clockwise by the heading;
* edges that cross are found with the same segment-intersection predicate;
* the intersection polygon is sorted by angle around its centroid;
* the area is accumulated as a triangle fan from the first vertex.

Keeping the same maths means the numbers agree with the CUDA implementation, and
it runs on any platform (no GPU needed).
"""
import math

import numba
import numpy as np


def div_up(m, n):
    return m // n + (m % n > 0)


@numba.njit(cache=True, fastmath=False)
def _trangle_area(ax, ay, bx, by, cx, cy):
    return ((ax - cx) * (by - cy) - (ay - cy) * (bx - cx)) / 2.0


@numba.njit(cache=True, fastmath=False)
def _area(int_pts, num_of_inter):
    """Area of the intersection polygon stored flat as [x0, y0, x1, y1, ...]."""
    area_val = 0.0
    for i in range(num_of_inter - 2):
        area_val += abs(_trangle_area(
            int_pts[0], int_pts[1],
            int_pts[2 * i + 2], int_pts[2 * i + 3],
            int_pts[2 * i + 4], int_pts[2 * i + 5]))
    return area_val


@numba.njit(cache=True, fastmath=False)
def _sort_vertex_in_convex_polygon(int_pts, num_of_inter):
    """Insertion sort of the polygon vertices by angle around the centroid."""
    if num_of_inter > 0:
        center_x = 0.0
        center_y = 0.0
        for i in range(num_of_inter):
            center_x += int_pts[2 * i]
            center_y += int_pts[2 * i + 1]
        center_x /= num_of_inter
        center_y /= num_of_inter

        vs = np.zeros(num_of_inter, dtype=numba.float32)
        for i in range(num_of_inter):
            vx = int_pts[2 * i] - center_x
            vy = int_pts[2 * i + 1] - center_y
            d = math.sqrt(vx * vx + vy * vy)
            if d == 0.0:
                # Duplicate vertex (coincident corners when the two boxes share
                # an edge): keep it in place with a neutral angle instead of
                # dividing by zero.
                vs[i] = 0.0
                continue
            vx = vx / d
            vy = vy / d
            if vy < 0:
                vx = -2 - vx
            vs[i] = vx

        for i in range(1, num_of_inter):
            if vs[i - 1] > vs[i]:
                temp = vs[i]
                tx = int_pts[2 * i]
                ty = int_pts[2 * i + 1]
                j = i
                while j > 0 and vs[j - 1] > temp:
                    vs[j] = vs[j - 1]
                    int_pts[j * 2] = int_pts[2 * j - 2]
                    int_pts[j * 2 + 1] = int_pts[2 * j - 1]
                    j -= 1
                vs[j] = temp
                int_pts[j * 2] = tx
                int_pts[j * 2 + 1] = ty


@numba.njit(cache=True, fastmath=False)
def _line_segment_intersection(pts1, pts2, i, j, temp_pts):
    A0 = pts1[2 * i]
    A1 = pts1[2 * i + 1]
    i1 = (i + 1) % 4
    B0 = pts1[2 * i1]
    B1 = pts1[2 * i1 + 1]
    C0 = pts2[2 * j]
    C1 = pts2[2 * j + 1]
    j1 = (j + 1) % 4
    D0 = pts2[2 * j1]
    D1 = pts2[2 * j1 + 1]

    BA0 = B0 - A0
    BA1 = B1 - A1
    DA0 = D0 - A0
    DA1 = D1 - A1
    CA0 = C0 - A0
    CA1 = C1 - A1

    acd = DA1 * CA0 > CA1 * DA0
    bcd = (D1 - B1) * (C0 - B0) > (C1 - B1) * (D0 - B0)
    if acd != bcd:
        abc = CA1 * BA0 > BA1 * CA0
        abd = DA1 * BA0 > BA1 * DA0
        if abc != abd:
            DC0 = D0 - C0
            DC1 = D1 - C1
            ABBA = A0 * B1 - B0 * A1
            CDDC = C0 * D1 - D0 * C1
            DH = BA1 * DC0 - BA0 * DC1
            Dx = ABBA * DC0 - BA0 * CDDC
            Dy = ABBA * DC1 - BA1 * CDDC
            temp_pts[0] = Dx / DH
            temp_pts[1] = Dy / DH
            return True
    return False


@numba.njit(cache=True, fastmath=False)
def _point_in_quadrilateral(pt_x, pt_y, corners):
    ab0 = corners[2] - corners[0]
    ab1 = corners[3] - corners[1]
    ad0 = corners[6] - corners[0]
    ad1 = corners[7] - corners[1]
    ap0 = pt_x - corners[0]
    ap1 = pt_y - corners[1]

    abab = ab0 * ab0 + ab1 * ab1
    abap = ab0 * ap0 + ab1 * ap1
    adad = ad0 * ad0 + ad1 * ad1
    adap = ad0 * ap0 + ad1 * ap1

    # Tolerance: a vertex of the quad must count as "inside" itself, but in
    # float32 the dot products for its own corner can overshoot the bounds by a
    # few ULPs (measured ~1.7e-6 relative). The original CUDA kernel got away
    # without this because it compiles with fastmath, which rounds those
    # products to exactly the boundary; on the CPU we need the epsilon.
    # Scale it with the squared edge lengths so it works for any box size.
    eps_ab = 1e-4 * abab
    eps_ad = 1e-4 * adad
    return (abab + eps_ab >= abap and abap >= -eps_ab
            and adad + eps_ad >= adap and adap >= -eps_ad)


@numba.njit(cache=True, fastmath=False)
def _quadrilateral_intersection(pts1, pts2, int_pts):
    num_of_inter = 0
    for i in range(4):
        if _point_in_quadrilateral(pts1[2 * i], pts1[2 * i + 1], pts2):
            int_pts[num_of_inter * 2] = pts1[2 * i]
            int_pts[num_of_inter * 2 + 1] = pts1[2 * i + 1]
            num_of_inter += 1
        if _point_in_quadrilateral(pts2[2 * i], pts2[2 * i + 1], pts1):
            int_pts[num_of_inter * 2] = pts2[2 * i]
            int_pts[num_of_inter * 2 + 1] = pts2[2 * i + 1]
            num_of_inter += 1

    temp_pts = np.zeros(2, dtype=numba.float32)
    for i in range(4):
        for j in range(4):
            if _line_segment_intersection(pts1, pts2, i, j, temp_pts):
                int_pts[num_of_inter * 2] = temp_pts[0]
                int_pts[num_of_inter * 2 + 1] = temp_pts[1]
                num_of_inter += 1
    return num_of_inter


@numba.njit(cache=True, fastmath=False)
def _rbbox_to_corners(corners, rbbox):
    """Corners generated clockwise and rotated clockwise (as in the CUDA code)."""
    angle = rbbox[4]
    a_cos = math.cos(angle)
    a_sin = math.sin(angle)
    center_x = rbbox[0]
    center_y = rbbox[1]
    x_d = rbbox[2]
    y_d = rbbox[3]

    corners_x = np.empty(4, dtype=numba.float32)
    corners_y = np.empty(4, dtype=numba.float32)
    corners_x[0] = -x_d / 2
    corners_x[1] = -x_d / 2
    corners_x[2] = x_d / 2
    corners_x[3] = x_d / 2
    corners_y[0] = -y_d / 2
    corners_y[1] = y_d / 2
    corners_y[2] = y_d / 2
    corners_y[3] = -y_d / 2

    for i in range(4):
        corners[2 * i] = a_cos * corners_x[i] + a_sin * corners_y[i] + center_x
        corners[2 * i + 1] = -a_sin * corners_x[i] + a_cos * corners_y[i] + center_y


@numba.njit(cache=True, fastmath=False)
def _inter(rbbox1, rbbox2):
    corners1 = np.empty(8, dtype=numba.float32)
    corners2 = np.empty(8, dtype=numba.float32)
    # Up to 4+4 contained vertices plus 4x4 edge crossings (with duplicates).
    intersection_corners = np.zeros(2 * 16, dtype=numba.float32)

    _rbbox_to_corners(corners1, rbbox1)
    _rbbox_to_corners(corners2, rbbox2)

    num_intersection = _quadrilateral_intersection(corners1, corners2, intersection_corners)
    _sort_vertex_in_convex_polygon(intersection_corners, num_intersection)
    return _area(intersection_corners, num_intersection)


@numba.njit(cache=True, fastmath=False)
def _dev_rotate_iou_eval(rbox1, rbox2, criterion):
    area1 = rbox1[2] * rbox1[3]
    area2 = rbox2[2] * rbox2[3]
    area_inter = _inter(rbox1, rbox2)
    if criterion == -1:
        union = area1 + area2 - area_inter
        if union > 0.0:
            return area_inter / union
        return 0.0
    elif criterion == 0:
        if area1 > 0.0:
            return area_inter / area1
        return 0.0
    elif criterion == 1:
        if area2 > 0.0:
            return area_inter / area2
        return 0.0
    else:
        return area_inter


@numba.njit(cache=True, parallel=True, fastmath=False)
def _rotate_iou_kernel(boxes, query_boxes, iou, criterion):
    """iou[i, j] = rotated IoU of boxes[i] and query_boxes[j].

    Parallelised over rows: each thread owns one detection and writes only its
    own row, so no locking is needed.
    """
    n = boxes.shape[0]
    k = query_boxes.shape[0]
    for i in numba.prange(n):
        for j in range(k):
            iou[i, j] = _dev_rotate_iou_eval(boxes[i], query_boxes[j], criterion)


def rotate_iou_gpu_eval(boxes, query_boxes, criterion=-1, device_id=0):
    """Rotated box IoU for [x, y, dx, dy, angle] boxes.

    Drop-in replacement for the `numba.cuda` implementation of the same name.

    Args:
        boxes: (N, 5) rbboxes: centers, dims, angles (clockwise when positive).
        query_boxes: (K, 5) rbboxes.
        criterion: -1 for IoU, 0 for intersection/area1, 1 for intersection/area2.
        device_id: kept for API compatibility; ignored (this runs on the CPU).
    """
    box_dtype = np.asarray(boxes).dtype
    # The algorithm operates on float32, like the original CUDA kernel.
    boxes = np.ascontiguousarray(boxes, dtype=np.float32)
    query_boxes = np.ascontiguousarray(query_boxes, dtype=np.float32)

    n = boxes.shape[0]
    k = query_boxes.shape[0]
    if n == 0 or k == 0:
        return np.zeros((n, k), dtype=np.float32).astype(box_dtype)

    iou = np.zeros((n, k), dtype=np.float32)
    _rotate_iou_kernel(boxes, query_boxes, iou, criterion)
    return iou.astype(box_dtype)
