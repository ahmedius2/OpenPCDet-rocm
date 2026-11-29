import _init_path
import argparse
import datetime
import glob
import os
from pathlib import Path
from test import repeat_eval_ckpt

import torch
import torch.nn as nn
from tensorboardX import SummaryWriter

from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, model_fn_decorator
from pcdet.utils import common_utils
from eval_utils import eval_utils
from train_utils.optimization import build_optimizer, build_scheduler
from train_utils.train_utils import train_model


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config for training')

    parser.add_argument('--batch_size', type=int, default=None, required=False, help='batch size for training')
    parser.add_argument('--epochs', type=int, default=None, required=False, help='number of epochs to train for')
    parser.add_argument('--workers', type=int, default=4, help='number of workers for dataloader')
    parser.add_argument('--extra_tag', type=str, default='default', help='extra tag for this experiment')
    parser.add_argument('--ckpt', type=str, default=None, help='checkpoint to start from')
    parser.add_argument('--pretrained_model', type=str, default=None, help='pretrained_model')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none')
    parser.add_argument('--tcp_port', type=int, default=18888, help='tcp port for distrbuted training')
    parser.add_argument('--sync_bn', action='store_true', default=False, help='whether to use sync bn')
    parser.add_argument('--fix_random_seed', action='store_true', default=False, help='')
    parser.add_argument('--ckpt_save_interval', type=int, default=1, help='number of training epochs')
    parser.add_argument('--local_rank', type=int, default=None, help='local rank for distributed training')
    parser.add_argument('--max_ckpt_save_num', type=int, default=30, help='max number of saved checkpoint')
    parser.add_argument('--merge_all_iters_to_one_epoch', action='store_true', default=False, help='')
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER,
                        help='set extra config keys if needed')

    parser.add_argument('--max_waiting_mins', type=int, default=0,
                        help='how long the trailing evaluation waits for new checkpoints '
                             'before exiting. Training is over by the time this runs, so 0 '
                             '(exit as soon as every checkpoint is evaluated) is correct; '
                             'tools/test.py keeps its own 30-minute default for watch mode')
    parser.add_argument('--start_epoch', type=int, default=0, help='')
    parser.add_argument('--num_epochs_to_eval', type=int, default=0, help='number of checkpoints to be evaluated')
    parser.add_argument('--eval_every', type=int, default=0,
                        help='run evaluation every N epochs while training (0 = only at the end)')
    parser.add_argument('--save_to_file', action='store_true', default=False, help='')
    
    parser.add_argument('--use_tqdm_to_record', action='store_true', default=False, help='if True, the intermediate losses will not be logged to file, only tqdm will be used')
    parser.add_argument('--logger_iter_interval', type=int, default=50, help='')
    parser.add_argument('--ckpt_save_time_interval', type=int, default=300, help='in terms of seconds')
    parser.add_argument('--wo_gpu_stat', action='store_true', help='')
    parser.add_argument('--use_amp', action='store_true', help='use mix precision training')
    parser.add_argument('--skip_nonfinite_grad', action='store_true',
                        help='skip batches whose gradient contains NaN/Inf instead of '
                             'applying them. Strongly recommended with --amp_dtype bf16, '
                             'which has no GradScaler to catch overflow for you')
    parser.add_argument('--amp_dtype', type=str, default='fp16', choices=['fp16', 'bf16'],
                        help='dtype for --use_amp. bf16 keeps fp32 range (no gradient '
                             'scaling) and is required for PillarNet, whose sparse-conv '
                             'weight gradients overflow fp16')
    

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(args.cfg_file.split('/')[1:-1])  # remove 'cfgs' and 'xxxx.yaml'
    
    args.use_amp = args.use_amp or cfg.OPTIMIZATION.get('USE_AMP', False)


    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    return args, cfg


def main():
    args, cfg = parse_config()
    amp_dtype = torch.bfloat16 if args.amp_dtype == 'bf16' else torch.float16
    if args.launcher == 'none':
        dist_train = False
        total_gpus = 1
    else:
        if args.local_rank is None:
            args.local_rank = int(os.environ.get('LOCAL_RANK', '0'))
            
        total_gpus, cfg.LOCAL_RANK = getattr(common_utils, 'init_dist_%s' % args.launcher)(
            args.tcp_port, args.local_rank, backend='nccl'
        )
        dist_train = True

    if args.batch_size is None:
        args.batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    else:
        assert args.batch_size % total_gpus == 0, 'Batch size should match the number of gpus'
        args.batch_size = args.batch_size // total_gpus

    args.epochs = cfg.OPTIMIZATION.NUM_EPOCHS if args.epochs is None else args.epochs

    if args.fix_random_seed:
        common_utils.set_random_seed(666 + cfg.LOCAL_RANK)

    output_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag
    ckpt_dir = output_dir / 'ckpt'
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / ('train_%s.log' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    # log to file
    logger.info('**********************Start logging**********************')
    gpu_list = os.environ['CUDA_VISIBLE_DEVICES'] if 'CUDA_VISIBLE_DEVICES' in os.environ.keys() else 'ALL'
    logger.info('CUDA_VISIBLE_DEVICES=%s' % gpu_list)

    if dist_train:
        logger.info('Training in distributed mode : total_batch_size: %d' % (total_gpus * args.batch_size))
    else:
        logger.info('Training with a single process')
        
    for key, val in vars(args).items():
        logger.info('{:16} {}'.format(key, val))
    log_config_to_file(cfg, logger=logger)
    if cfg.LOCAL_RANK == 0:
        os.system('cp %s %s' % (args.cfg_file, output_dir))

    tb_log = SummaryWriter(log_dir=str(output_dir / 'tensorboard')) if cfg.LOCAL_RANK == 0 else None

    logger.info("----------- Create dataloader & network & optimizer -----------")
    train_set, train_loader, train_sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_train, workers=args.workers,
        logger=logger,
        training=True,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        total_epochs=args.epochs,
        seed=666 if args.fix_random_seed else None
    )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=train_set)
    if args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda()

    # Mid-training evaluation loader.
    #
    # IMPORTANT: build this *before* forking any other DataLoader workers and
    # keep a reference for the whole run. Building it later (after CUDA has been
    # initialised and after the train iterator exists) forks new worker
    # processes into a CUDA-initialised parent, which is unsafe and deadlocked
    # the training loop on the epoch boundary.
    eval_loader = eval_set = None
    eval_output_dir = output_dir / 'eval' / 'eval_with_train'
    if args.eval_every > 0:
        eval_output_dir.mkdir(parents=True, exist_ok=True)
        eval_set, eval_loader, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
            batch_size=args.batch_size, dist=False, workers=args.workers,
            logger=logger, training=False
        )

    optimizer = build_optimizer(model, cfg.OPTIMIZATION)

    # load checkpoint if it is possible
    start_epoch = it = 0
    last_epoch = -1
    if args.pretrained_model is not None:
        model.load_params_from_file(filename=args.pretrained_model, to_cpu=dist_train, logger=logger)

    if args.ckpt is not None:
        it, start_epoch = model.load_params_with_optimizer(args.ckpt, to_cpu=dist_train, optimizer=optimizer, logger=logger)
        last_epoch = start_epoch + 1
    else:
        ckpt_list = glob.glob(str(ckpt_dir / '*.pth'))
              
        if len(ckpt_list) > 0:
            ckpt_list.sort(key=os.path.getmtime)
            while len(ckpt_list) > 0:
                try:
                    it, start_epoch = model.load_params_with_optimizer(
                        ckpt_list[-1], to_cpu=dist_train, optimizer=optimizer, logger=logger
                    )
                    last_epoch = start_epoch + 1
                    break
                except:
                    ckpt_list = ckpt_list[:-1]

    model.train()  # before wrap to DistributedDataParallel to support fixed some parameters
    if dist_train:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[cfg.LOCAL_RANK % torch.cuda.device_count()])
    logger.info(f'----------- Model {cfg.MODEL.NAME} created, param count: {sum([m.numel() for m in model.parameters()])} -----------')
    logger.info(model)

    lr_scheduler, lr_warmup_scheduler = build_scheduler(
        optimizer, total_iters_each_epoch=len(train_loader), total_epochs=args.epochs,
        last_epoch=last_epoch, optim_cfg=cfg.OPTIMIZATION
    )

    # -----------------------start training---------------------------
    logger.info('**********************Start training %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    # Optional mid-training evaluation hook (loader built above, before training
    # started, to avoid forking CUDA-tainted workers mid-run).
    eval_callback = None
    if args.eval_every > 0:
        # Tracks the iterator handed to the current evaluation. `loader._iterator`
        # is NOT usable for this: on this PyTorch build it stays None even after
        # `iter(loader)`, so the previous version of this helper found nothing,
        # silently did nothing, and the eval workers lived until the GC happened
        # to collect the iterator. Measured: a --workers 4 run had 8 live workers
        # (~2 GB each), pushing the host into swap and roughly halving throughput.
        eval_iter_state = {'it': None}

        def _live_worker_pids():
            """PIDs of DataLoader worker processes parented to this process."""
            out = set()
            me = os.getpid()
            try:
                for pid in os.listdir('/proc'):
                    if not pid.isdigit():
                        continue
                    try:
                        with open('/proc/%s/stat' % pid) as f:
                            stat = f.read()
                        rparen = stat.rindex(')')
                        comm = stat[stat.index('(') + 1:rparen]
                        if int(stat[rparen + 2:].split()[1]) != me:
                            continue
                    except (OSError, ValueError):
                        continue
                    if comm.lstrip('[') == 'pt_data_worker':
                        out.add(int(pid))
            except OSError:
                pass
            return out

        _worker_pids_before = set()

        def _shutdown_loader_workers():
            """Terminate the current eval iterator's workers now (not on GC)."""
            it, eval_iter_state['it'] = eval_iter_state['it'], None
            if it is not None:
                try:
                    it._shutdown_workers()
                    return
                except Exception:
                    pass
            # No iterator handle (it stays None on this PyTorch build), so reap
            # the eval loader's workers by PID. We must NOT kill every
            # pt_data_worker child: the *train* loader's workers look identical
            # and killing them corrupts the training loop. Only the workers
            # created after this evaluation began can belong to the eval loader,
            # which `_worker_pids_before` records.
            try:
                parent = os.getpid()
                for pid in os.listdir('/proc'):
                    if not pid.isdigit() or int(pid) in _worker_pids_before:
                        continue
                    try:
                        with open('/proc/%s/stat' % pid) as f:
                            stat = f.read()
                        rparen = stat.rindex(')')
                        comm = stat[stat.index('(') + 1:rparen]
                        if int(stat[rparen + 2:].split()[1]) != parent:
                            continue
                    except (OSError, ValueError):
                        continue
                    # DataLoader workers set their process *name* to
                    # "pt_data_worker"; the cmdline is still `python3 ...`, so
                    # matching on cmdline silently matches nothing.
                    if comm.lstrip('[') == 'pt_data_worker':
                        os.kill(int(pid), 9)
                        os.waitpid(int(pid), os.WNOHANG)
            except OSError:
                pass

        def eval_callback(model, trained_epoch):
            """Evaluate `model` in-place on the val split and log the metrics."""
            unwrapped = model.module if hasattr(model, 'module') else model
            was_training = unwrapped.training
            unwrapped.eval()
            # Snapshot the train loader's worker PIDs so the reaper below cannot
            # mistake them for the eval loader's.
            nonlocal _worker_pids_before
            _worker_pids_before = _live_worker_pids()
            try:
                # eval_one_epoch() needs the DataLoader (it reads
                # `dataloader.dataset`), so pass the loader, not an iterator.
                # We still record the iterator it creates so its workers can be
                # shut down deterministically in `finally` - `loader._iterator`
                # is not usable for that (it stays None on this PyTorch build).
                eval_utils.eval_one_epoch(
                    cfg, args, unwrapped, eval_loader, trained_epoch, logger,
                    dist_test=False, result_dir=eval_output_dir
                )
                eval_iter_state['it'] = getattr(eval_loader, '_iterator', None)
            finally:
                _shutdown_loader_workers()
                import gc
                gc.collect()
                if was_training:
                    unwrapped.train()


    train_model(
        model,
        optimizer,
        train_loader,
        model_func=model_fn_decorator(),
        lr_scheduler=lr_scheduler,
        optim_cfg=cfg.OPTIMIZATION,
        start_epoch=start_epoch,
        total_epochs=args.epochs,
        start_iter=it,
        rank=cfg.LOCAL_RANK,
        tb_log=tb_log,
        ckpt_save_dir=ckpt_dir,
        train_sampler=train_sampler,
        lr_warmup_scheduler=lr_warmup_scheduler,
        ckpt_save_interval=args.ckpt_save_interval,
        max_ckpt_save_num=args.max_ckpt_save_num,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch, 
        logger=logger, 
        logger_iter_interval=args.logger_iter_interval,
        ckpt_save_time_interval=args.ckpt_save_time_interval,
        use_logger_to_record=not args.use_tqdm_to_record, 
        show_gpu_stat=not args.wo_gpu_stat,
        use_amp=args.use_amp,
        amp_dtype=amp_dtype,
        skip_nonfinite_grad=args.skip_nonfinite_grad,
        cfg=cfg,
        eval_every=args.eval_every,
        eval_callback=eval_callback,
    )

    if hasattr(train_set, 'use_shared_memory') and train_set.use_shared_memory:
        train_set.clean_shared_memory()

    logger.info('**********************End training %s/%s(%s)**********************\n\n\n'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    logger.info('**********************Start evaluation %s/%s(%s)**********************' %
                (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))
    test_set, test_loader, sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_train, workers=args.workers, logger=logger, training=False
    )
    eval_output_dir = output_dir / 'eval' / 'eval_with_train'
    eval_output_dir.mkdir(parents=True, exist_ok=True)
    args.start_epoch = max(args.epochs - args.num_epochs_to_eval, 0)  # Only evaluate the last args.num_epochs_to_eval epochs

    repeat_eval_ckpt(
        model.module if dist_train else model,
        test_loader, args, eval_output_dir, logger, ckpt_dir,
        dist_test=dist_train
    )
    logger.info('**********************End evaluation %s/%s(%s)**********************' %
                (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))


if __name__ == '__main__':
    main()
