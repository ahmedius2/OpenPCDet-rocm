"""Run inference on one point cloud and print the predictions.

This is the `tools/demo.py` inference path split from the open3d/mayavi
visualisation, so it can be validated headless (e.g. inside CI or a ROCm
container without a display server).

Usage (from the `tools/` directory):
    python rocm_infer_test.py --cfg_file cfgs/kitti_models/pointpillar.yaml \
        --ckpt /path/to/checkpoint.pth --data_path /path/to/000000.bin --device cuda
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


class DemoDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, ext='.bin'):
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training,
            root_path=root_path, logger=logger
        )
        self.root_path = root_path
        self.ext = ext
        data_file_list = sorted([p.name for p in Path(root_path).glob(f'*{ext}')])
        self.sample_file_list = [Path(root_path) / f for f in data_file_list]

    def __len__(self):
        return len(self.sample_file_list)

    def __getitem__(self, index):
        points = np.fromfile(str(self.sample_file_list[index]), dtype=np.float32).reshape(-1, 4)
        input_dict = {'points': points, 'frame_id': index}
        return self.prepare_data(data_dict=input_dict)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg_file', required=True)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--ext', default='.bin')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    logger = common_utils.create_logger()
    cfg_from_yaml_file(args.cfg_file, cfg)
    dataset = DemoDataset(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
        root_path=Path(args.data_path), ext=args.ext, logger=logger
    )
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.to(args.device)
    model.eval()

    with torch.no_grad():
        for idx in range(len(dataset)):
            data_dict = dataset.collate_batch([dataset[idx]])
            load_data_to_gpu(data_dict, device=args.device)
            pred_dicts, _ = model.forward(data_dict)
            boxes = pred_dicts[0]['pred_boxes']
            scores = pred_dicts[0]['pred_scores']
            labels = pred_dicts[0]['pred_labels']
            print(f'sample {idx}: {boxes.shape[0]} boxes, device={boxes.device}, '
                  f'top scores={[round(float(s), 4) for s in scores[:5]]}, '
                  f'labels={labels[:5].tolist()}')
            assert boxes.device.type == torch.device(args.device).type
    print('inference ok')


if __name__ == '__main__':
    main()
