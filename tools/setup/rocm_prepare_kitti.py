"""Prepare KITTI info pickles + gt_database for this machine.

Run from the `tools/` directory, like the other scripts:

    python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos \
        cfgs/dataset_configs/kitti_dataset.yaml

That hard-codes `DATA_PATH` from the yaml, so this wrapper just overrides it to
`../data/kitti` (the path the shipped configs expect) or `--data-path`, and
calls the same code.
"""
import argparse
from pathlib import Path

from easydict import EasyDict

from pcdet.config import cfg_from_yaml_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg_file', default='cfgs/dataset_configs/kitti_dataset.yaml')
    parser.add_argument('--data-path', default='../data/kitti',
                        help='KITTI root (default: ../data/kitti)')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    from pcdet.datasets.kitti.kitti_dataset import create_kitti_infos

    dataset_cfg = EasyDict()
    cfg_from_yaml_file(args.cfg_file, dataset_cfg)
    dataset_cfg.DATA_PATH = args.data_path

    root = Path(args.data_path)
    create_kitti_infos(
        dataset_cfg=dataset_cfg,
        class_names=['Car', 'Pedestrian', 'Cyclist'],
        data_path=root,
        save_path=root,
        workers=args.workers,
    )


if __name__ == '__main__':
    main()
