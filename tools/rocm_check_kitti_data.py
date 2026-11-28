"""Validate the extracted KITTI files are not truncated/corrupt.

Checks that every velodyne .bin has a size that is a multiple of 16 bytes
(4 x float32) and a plausible point count, every PNG decodes, and every
label/calib file parses.
"""
import argparse
import glob
import os
import sys

import numpy as np


def check_velodyne(split_dir, expected_ids=None, limit=None):
    files = sorted(glob.glob(os.path.join(split_dir, 'velodyne', '*.bin')))
    if limit:
        files = files[:limit]
    bad = []
    counts = []
    for i, f in enumerate(files):
        size = os.path.getsize(f)
        if size == 0 or size % 16 != 0:
            bad.append((f, f'bad size {size}'))
            continue
        pts = np.fromfile(f, dtype=np.float32)
        if pts.size % 4 != 0:
            bad.append((f, f'ragged {pts.size}'))
            continue
        pts = pts.reshape(-1, 4)
        n = pts.shape[0]
        counts.append(n)
        # Sanity: plausible point count and ranges for a Velodyne HDL-64E.
        if not (1000 <= n <= 200000):
            bad.append((f, f'implausible point count {n}'))
        elif not (np.isfinite(pts).all()):
            bad.append((f, 'non-finite values'))
        elif pts[:, 0].min() < -200 or pts[:, 0].max() > 200:
            bad.append((f, f'x out of range {pts[:,0].min():.0f}..{pts[:,0].max():.0f}'))
        elif not (0.0 <= pts[:, 3].min() and pts[:, 3].max() <= 1.0 + 1e-6):
            bad.append((f, f'intensity out of [0,1]: {pts[:,3].min():.2f}..{pts[:,3].max():.2f}'))
    print(f'  velodyne {os.path.basename(split_dir):9s} {len(files):5d} files, '
          f'points {min(counts) if counts else 0}..{max(counts) if counts else 0}, '
          f'{len(bad)} bad')
    for f, why in bad[:5]:
        print(f'    BAD {os.path.basename(f)}: {why}')
    return bad


def check_images(split_dir, limit=None):
    import cv2
    files = sorted(glob.glob(os.path.join(split_dir, 'image_2', '*.png')))
    if limit:
        files = files[:limit]
    bad = []
    shapes = set()
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            bad.append((f, 'unreadable'))
            continue
        shapes.add(img.shape)
        if img.shape[0] < 100 or img.shape[1] < 100:
            bad.append((f, f'tiny {img.shape}'))
    print(f'  image_2  {os.path.basename(split_dir):9s} {len(files):5d} files, '
          f'shapes {sorted(shapes)[:3]}, {len(bad)} bad')
    for f, why in bad[:5]:
        print(f'    BAD {os.path.basename(f)}: {why}')
    return bad


def check_labels(split_dir):
    files = sorted(glob.glob(os.path.join(split_dir, 'label_2', '*.txt')))
    bad = []
    n_objects = 0
    for f in files:
        with open(f) as fh:
            for line in fh:
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 15:
                    bad.append((f, f'{len(parts)} fields'))
                    break
                try:
                    [float(v) for v in parts[1:]]
                except ValueError:
                    bad.append((f, 'non-numeric field'))
                    break
                n_objects += 1
    print(f'  label_2  {os.path.basename(split_dir):9s} {len(files):5d} files, '
          f'{n_objects} objects, {len(bad)} bad')
    return bad


def check_calib(split_dir):
    files = sorted(glob.glob(os.path.join(split_dir, 'calib', '*.txt')))
    bad = []
    for f in files:
        keys = {}
        with open(f) as fh:
            for line in fh:
                if not line.strip():      # KITTI calib files end with a blank line
                    continue
                if ':' not in line:
                    bad.append((f, 'malformed line'))
                    break
                k, v = line.split(':', 1)
                vals = v.split()
                if len(vals) not in (9, 12):
                    bad.append((f, f'{k} has {len(vals)} values'))
                    break
                keys[k] = np.array([float(x) for x in vals])
        if 'P2' not in keys or 'Tr_velo_to_cam' not in keys:
            bad.append((f, 'missing P2/Tr_velo_to_cam'))
    print(f'  calib    {os.path.basename(split_dir):9s} {len(files):5d} files, {len(bad)} bad')
    return bad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='../data/kitti',
                        help='KITTI root (default: ../data/kitti, the path the '
                             'shipped configs expect relative to tools/)')
    args = parser.parse_args()
    root = args.root

    print('validating extracted KITTI data in %s\n' % root)
    bad = []
    for split in ('training', 'testing'):
        d = os.path.join(root, split)
        if not os.path.isdir(d):
            continue
        bad += check_velodyne(d)
        bad += check_images(d)
        if split == 'training':
            bad += check_labels(d)
        bad += check_calib(d)
    print()
    if bad:
        print(f'FAILED: {len(bad)} problems')
        sys.exit(1)
    print('all extracted files look valid')


if __name__ == '__main__':
    main()
