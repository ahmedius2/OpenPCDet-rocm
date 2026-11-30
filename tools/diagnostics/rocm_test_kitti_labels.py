"""Validate the KITTI label/calibration handling on the real dataset.

This does not need the (large) velodyne archive: it parses real KITTI labels and
calibration, converts boxes to the LiDAR frame and back, and runs the evaluator
with the ground truth as predictions. It exercises exactly the code paths that
`pcdet/datasets/kitti` and the ROCm rotated-IoU fallback use.
"""
import argparse
import glob
import os

import numpy as np

from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
from pcdet.utils import box_utils
from pcdet.utils.calibration_kitti import Calibration


def load_label_2(path):
    names, trunc, occl, alpha, bbox, dims, loc, ry = [], [], [], [], [], [], [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 15:
                continue
            names.append(parts[0])
            trunc.append(float(parts[1]))
            occl.append(int(float(parts[2])))
            alpha.append(float(parts[3]))
            bbox.append([float(v) for v in parts[4:8]])
            dims.append([float(v) for v in parts[8:11]])
            loc.append([float(v) for v in parts[11:14]])
            ry.append(float(parts[14]))
    return dict(
        name=np.array(names), truncated=np.array(trunc), occluded=np.array(occl),
        alpha=np.array(alpha), bbox=np.array(bbox, dtype=np.float64),
        dimensions=np.array(dims), location=np.array(loc),
        rotation_y=np.array(ry),
        # These two are added by the repo's info generation; harmless here.
        difficulty=np.zeros(len(names), dtype=np.int32),
        score=np.zeros(len(names)),
        num_points_in_gt=np.zeros(len(names), dtype=np.int32),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='../data/kitti',
                        help='KITTI root (default: ../data/kitti)')
    parser.add_argument('--num', type=int, default=200)
    args = parser.parse_args()

    label_paths = sorted(glob.glob(os.path.join(args.root, 'training', 'label_2', '*.txt')))[:args.num]
    assert label_paths, 'no labels found'
    print(f'checking {len(label_paths)} real KITTI frames')

    gt_annos, dt_annos = [], []
    max_roundtrip_err = 0.0
    for lp in label_paths:
        idx = os.path.basename(lp)[:-4]
        calib = Calibration(os.path.join(args.root, 'training', 'calib', idx + '.txt'))
        gt = load_label_2(lp)
        gt_annos.append(gt)
        if len(gt['name']) == 0:
            dt_annos.append(dict(gt, boxes_lidar=np.zeros((0, 7))))
            continue

        boxes_cam = np.concatenate(
            [gt['location'], gt['dimensions'], gt['rotation_y'][:, None]], axis=1).astype(np.float32)
        boxes_lidar = box_utils.boxes3d_kitti_camera_to_lidar(boxes_cam, calib)
        # Round-trip must be exact (this is the conversion the dataset applies).
        back = box_utils.boxes3d_lidar_to_kitti_camera(boxes_lidar, calib)
        max_roundtrip_err = max(max_roundtrip_err, float(np.abs(back - boxes_cam).max()))
        dt_annos.append(dict(gt, boxes_lidar=boxes_lidar))

    print(f'camera<->lidar round-trip max error: {max_roundtrip_err:.2e}')
    assert max_roundtrip_err < 1e-3

    metric, _ = kitti_eval.get_official_eval_result(
        gt_annos, dt_annos, ['Car', 'Pedestrian', 'Cyclist'])
    print(metric)
    # Car / Pedestrian have plenty of instances and must be perfect. Cyclist is
    # sparse in a 200-frame slice, so it is only reported, not asserted.
    car_ped = [float(line.split(':')[1].split(',')[0])
               for line in metric.splitlines()
               if line.startswith('3d   AP')][:4]  # 4 = Car x2 + Pedestrian x2
    worst = min(car_ped)
    print('worst Car/Pedestrian 3D AP (easy):', worst)
    assert worst > 99.0, 'evaluator did not reproduce ground truth as perfect'
    print('real KITTI labels + evaluator: ok')


if __name__ == '__main__':
    main()
