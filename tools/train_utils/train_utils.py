import os
import shutil

import torch
import tqdm
import time
import glob
from torch.nn.utils import clip_grad_norm_
from pcdet.utils import common_utils, commu_utils


def _shutdown_iter_workers(dl_iter):
    """Terminate a DataLoader iterator's worker processes now (not on GC)."""
    if dl_iter is None:
        return
    try:
        dl_iter._shutdown_workers()
    except Exception:
        pass


def grad_has_nonfinite(model):
    """True if any parameter gradient contains NaN/Inf."""
    for p in model.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return True
    return False


def train_one_epoch(model, optimizer, train_loader, model_func, lr_scheduler, accumulated_iter, optim_cfg,
                    rank, tbar, total_it_each_epoch, dataloader_iter, tb_log=None, leave_pbar=False, 
                    use_logger_to_record=False, logger=None, logger_iter_interval=50, cur_epoch=None, 
                    total_epochs=None, ckpt_save_dir=None, ckpt_save_time_interval=300, show_gpu_stat=False, use_amp=False,
                    amp_dtype=torch.float16, skip_nonfinite_grad=False):
    if total_it_each_epoch == len(train_loader):
        dataloader_iter = iter(train_loader)

    ckpt_save_cnt = 1
    start_it = accumulated_iter % total_it_each_epoch
    skipped_steps = 0

    scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and amp_dtype == torch.float16),
                                  init_scale=optim_cfg.get('LOSS_SCALE_FP16', 2.0**16))
    if rank == 0:
        pbar = tqdm.tqdm(total=total_it_each_epoch, leave=leave_pbar, desc='train', dynamic_ncols=True)
        data_time = common_utils.AverageMeter()
        batch_time = common_utils.AverageMeter()
        forward_time = common_utils.AverageMeter()
        losses_m = common_utils.AverageMeter()

    end = time.time()
    for cur_it in range(start_it, total_it_each_epoch):
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            # The old iterator is exhausted: shut its workers down explicitly
            # before replacing it, otherwise they linger until GC (or forever if
            # something still references the old iterator).
            _shutdown_iter_workers(dataloader_iter)
            dataloader_iter = iter(train_loader)
            batch = next(dataloader_iter)
        
        data_timer = time.time()
        cur_data_time = data_timer - end

        lr_scheduler.step(accumulated_iter, cur_epoch)

        try:
            cur_lr = float(optimizer.lr)
        except:
            cur_lr = optimizer.param_groups[0]['lr']

        if tb_log is not None:
            tb_log.add_scalar('meta_data/learning_rate', cur_lr, accumulated_iter)

        model.train()
        optimizer.zero_grad()

        with torch.amp.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
            loss, tb_dict, disp_dict = model_func(model, batch)

        # Skip a non-finite step instead of applying it. Without this, a single
        # NaN/Inf batch poisons every parameter and the whole run trains on
        # garbage while still logging progress (this happened to PillarNet at
        # epoch 54 with bf16). With bf16 there is no GradScaler to catch it
        # automatically, so the check is explicit.
        #
        # `step_applied` gates the optimiser AND the loss bookkeeping below, so
        # a skipped batch does not pollute the running average. It must not
        # `continue`, which would skip the checkpoint timer and progress bar.
        step_applied = True
        skip_reason = None

        if not torch.isfinite(loss):
            step_applied = False
            skip_reason = 'non-finite loss (%.4g)' % loss.item()
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if skip_nonfinite_grad and grad_has_nonfinite(model):
                step_applied = False
                skip_reason = 'non-finite gradient'
            else:
                clip_grad_norm_(model.parameters(), optim_cfg.GRAD_NORM_CLIP)
                scaler.step(optimizer)
                scaler.update()

        if not step_applied:
            skipped_steps += 1
            optimizer.zero_grad(set_to_none=True)
            if rank == 0 and skipped_steps <= 20:
                logger.warning('skipped step %d: %s' % (accumulated_iter, skip_reason))

        accumulated_iter += 1
 
        cur_forward_time = time.time() - data_timer
        cur_batch_time = time.time() - end
        end = time.time()

        # average reduce
        avg_data_time = commu_utils.average_reduce_value(cur_data_time)
        avg_forward_time = commu_utils.average_reduce_value(cur_forward_time)
        avg_batch_time = commu_utils.average_reduce_value(cur_batch_time)

        # log to console and tensorboard
        if rank == 0:
            batch_size = batch.get('batch_size', None)
            
            data_time.update(avg_data_time)
            forward_time.update(avg_forward_time)
            batch_time.update(avg_batch_time)
            if step_applied:
                losses_m.update(loss.item(), batch_size)
            
            disp_dict.update({
                'loss': loss.item(), 'lr': cur_lr,
                'd_time': f'{data_time.val * 1000:.0f}ms', 'f_time': f'{forward_time.val * 1000:.0f}ms',
                'b_time': f'{batch_time.val * 1000:.0f}ms'
            })
            
            if use_logger_to_record:
                if accumulated_iter % logger_iter_interval == 0 or cur_it == start_it or cur_it + 1 == total_it_each_epoch:
                    trained_time_past_all = tbar.format_dict['elapsed']
                    second_each_iter = pbar.format_dict['elapsed'] / max(cur_it - start_it + 1, 1.0)

                    trained_time_each_epoch = pbar.format_dict['elapsed']
                    remaining_second_each_epoch = second_each_iter * (total_it_each_epoch - cur_it)
                    remaining_second_all = second_each_iter * ((total_epochs - cur_epoch) * total_it_each_epoch - cur_it)
                    
                    # Two lines so nothing wraps on a normal terminal.
                    #   line 1: progress + optimisation quality
                    #   line 2: per-iteration timings + epoch/run clock
                    # Timings are shown in ms (s has ~8% quantisation error at
                    # 2 decimals); "(avg N)" is the running mean since the start
                    # of the current epoch.
                    logger.info(
                        'Train: epoch {:>3d}/{}  iter {:>4d}/{}  '
                        'loss {loss.val:#.4g} (avg {loss.avg:#.4g})  '
                        'lr {lr:.3e}  step {acc_iter:,d}{skipped}'.format(
                            cur_epoch + 1, total_epochs,
                            cur_it, total_it_each_epoch,
                            loss=losses_m, lr=cur_lr, acc_iter=accumulated_iter,
                            skipped='  (skipped so far: %d)' % skipped_steps if skipped_steps else ''
                        )
                    )
                    logger.info(
                        '       data {dm:.0f}ms (avg {da:.0f})  '
                        'forward {fm:.0f}ms (avg {fa:.0f})  '
                        'batch {bm:.0f}ms (avg {ba:.0f})  '
                        '|  epoch {ep} (eta {erem})  '
                        'total {tp} (eta {trem})'.format(
                            dm=data_time.val * 1000, da=data_time.avg * 1000,
                            fm=forward_time.val * 1000, fa=forward_time.avg * 1000,
                            bm=batch_time.val * 1000, ba=batch_time.avg * 1000,
                            ep=fmt_duration(trained_time_each_epoch),
                            erem=fmt_duration(remaining_second_each_epoch),
                            tp=fmt_duration(trained_time_past_all),
                            trem=fmt_duration(remaining_second_all),
                        )
                    )
                    
                    # GPU utilisation: once per epoch, on the first logged line.
                    if show_gpu_stat and cur_it == start_it:
                        logger.info(get_gpu_stat())
            else:                
                pbar.update()
                pbar.set_postfix(dict(total_it=accumulated_iter))
                tbar.set_postfix(disp_dict)
                # tbar.refresh()

            if tb_log is not None:
                tb_log.add_scalar('train/loss', loss, accumulated_iter)
                tb_log.add_scalar('meta_data/learning_rate', cur_lr, accumulated_iter)
                for key, val in tb_dict.items():
                    tb_log.add_scalar('train/' + key, val, accumulated_iter)
            
            # save intermediate ckpt every {ckpt_save_time_interval} seconds         
            time_past_this_epoch = pbar.format_dict['elapsed']
            if time_past_this_epoch // ckpt_save_time_interval >= ckpt_save_cnt:
                ckpt_name = ckpt_save_dir / 'latest_model'
                save_checkpoint(
                    checkpoint_state(model, optimizer, cur_epoch, accumulated_iter), filename=ckpt_name,
                )
                logger.info(f'Save latest model to {ckpt_name}')
                ckpt_save_cnt += 1
                
    if rank == 0:
        pbar.close()
    return accumulated_iter


def train_model(model, optimizer, train_loader, model_func, lr_scheduler, optim_cfg,
                start_epoch, total_epochs, start_iter, rank, tb_log, ckpt_save_dir, train_sampler=None,
                lr_warmup_scheduler=None, ckpt_save_interval=1, max_ckpt_save_num=50,
                merge_all_iters_to_one_epoch=False, use_amp=False, amp_dtype=torch.float16,
                skip_nonfinite_grad=False,
                use_logger_to_record=False, logger=None, logger_iter_interval=None, ckpt_save_time_interval=None, show_gpu_stat=False, cfg=None,
                eval_every=0, eval_callback=None):
    accumulated_iter = start_iter

    # use for disable data augmentation hook
    hook_config = cfg.get('HOOK', None) 
    augment_disable_flag = False

    with tqdm.trange(start_epoch, total_epochs, desc='epochs', dynamic_ncols=True, leave=(rank == 0)) as tbar:
        total_it_each_epoch = len(train_loader)
        if merge_all_iters_to_one_epoch:
            assert hasattr(train_loader.dataset, 'merge_all_iters_to_one_epoch')
            train_loader.dataset.merge_all_iters_to_one_epoch(merge=True, epochs=total_epochs)
            total_it_each_epoch = len(train_loader) // max(total_epochs, 1)

        # Build the train iterator ONCE. Calling iter(train_loader) per epoch
        # created a new _MultiProcessingDataLoaderIter while the previous epoch's
        # iterator was still referenced, so its num_workers processes were never
        # shut down - a fresh set leaked every epoch (~2 GB each), eventually
        # pushing the host into swap. The inner loop already restarts the loader
        # on StopIteration, so one iterator is enough for the whole run.
        dataloader_iter = iter(train_loader)
        for cur_epoch in tbar:
            if train_sampler is not None:
                train_sampler.set_epoch(cur_epoch)

            # train one epoch
            if lr_warmup_scheduler is not None and cur_epoch < optim_cfg.WARMUP_EPOCH:
                cur_scheduler = lr_warmup_scheduler
            else:
                cur_scheduler = lr_scheduler
            
            augment_disable_flag = disable_augmentation_hook(hook_config, dataloader_iter, total_epochs, cur_epoch, cfg, augment_disable_flag, logger)
            accumulated_iter = train_one_epoch(
                model, optimizer, train_loader, model_func,
                lr_scheduler=cur_scheduler,
                accumulated_iter=accumulated_iter, optim_cfg=optim_cfg,
                rank=rank, tbar=tbar, tb_log=tb_log,
                leave_pbar=(cur_epoch + 1 == total_epochs),
                total_it_each_epoch=total_it_each_epoch,
                dataloader_iter=dataloader_iter, 
                
                cur_epoch=cur_epoch, total_epochs=total_epochs,
                use_logger_to_record=use_logger_to_record, 
                logger=logger, logger_iter_interval=logger_iter_interval,
                ckpt_save_dir=ckpt_save_dir, ckpt_save_time_interval=ckpt_save_time_interval, 
                show_gpu_stat=show_gpu_stat,
                use_amp=use_amp, amp_dtype=amp_dtype, skip_nonfinite_grad=skip_nonfinite_grad
            )

            # save trained model
            trained_epoch = cur_epoch + 1
            if trained_epoch % ckpt_save_interval == 0 and rank == 0:

                ckpt_list = glob.glob(str(ckpt_save_dir / 'checkpoint_epoch_*.pth'))
                ckpt_list.sort(key=os.path.getmtime)

                if ckpt_list.__len__() >= max_ckpt_save_num:
                    for cur_file_idx in range(0, len(ckpt_list) - max_ckpt_save_num + 1):
                        os.remove(ckpt_list[cur_file_idx])

                ckpt_name = ckpt_save_dir / ('checkpoint_epoch_%d' % trained_epoch)
                save_checkpoint(
                    checkpoint_state(model, optimizer, trained_epoch, accumulated_iter), filename=ckpt_name,
                )

            # optional mid-training evaluation
            if (eval_every > 0 and eval_callback is not None and rank == 0
                    and trained_epoch % eval_every == 0):
                if logger is not None:
                    logger.info('**********************Evaluating epoch %d**********************' % trained_epoch)
                eval_callback(model, trained_epoch)
                # evaluation switches the model to eval(); put it back to training
                model.train()


def fmt_duration(seconds):
    """Format a duration as `M:SS`, `H:MM:SS` or `Dd HH:MM:SS`.

    `tqdm.format_interval` pads the minutes for sub-hour values ('00:13') but not
    the hours for longer ones ('1:05:00'), which looks inconsistent in the log.
    """
    seconds = int(max(seconds, 0))
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return '%dd %d:%02d:%02d' % (days, hours, minutes, secs)
    if hours:
        return '%d:%02d:%02d' % (hours, minutes, secs)
    return '%d:%02d' % (minutes, secs)


def get_gpu_stat():
    """One-line GPU utilisation string, for whatever GPU vendor is present.

    `gpustat` only understands NVIDIA (`nvidia-smi`), so it just printed
    "command not found" on every call under ROCm. Try the vendor tools in order
    and fall back to torch's own accounting, which works everywhere.
    """
    # NVIDIA
    if shutil.which('gpustat'):
        out = os.popen('gpustat').read().strip()
        if out:
            return out
    if shutil.which('nvidia-smi'):
        out = os.popen(
            'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total '
            '--format=csv,noheader').read().strip()
        if out:
            return 'GPU ' + out.replace(', ', ' / ')

    # AMD: prefer torch's own accounting for VRAM (amd-smi's plain summary omits
    # it) and append utilisation from the vendor tool when available.
    amd_util = ''
    for exe in ('amd-smi', 'rocm-smi'):
        path = shutil.which(exe)
        if path is None:
            continue
        if exe == 'amd-smi':
            # `metric` is the only view that exposes HOTSPOT and FAN, which are
            # the numbers that matter for throttling; the one-line summary only
            # has the edge temperature.
            out = os.popen('%s metric 2>/dev/null' % path).read()
            fields = {}
            for line in out.splitlines():
                s = line.strip()
                for key in ('GFX_ACTIVITY', 'SOCKET_POWER', 'EDGE', 'HOTSPOT',
                            'MEM', 'THROTTLE_STATUS', 'RPM', 'USAGE'):
                    if s.startswith(key + ':'):
                        val = s.split(':', 1)[1].strip()
                        # first GPU only
                        if key not in fields:
                            fields[key] = val
            bits = []
            if 'GFX_ACTIVITY' in fields:
                bits.append('util ' + fields['GFX_ACTIVITY'])
            if 'EDGE' in fields:
                bits.append('edge ' + fields['EDGE'])
            if 'HOTSPOT' in fields:
                bits.append('hotspot ' + fields['HOTSPOT'])
            if 'MEM' in fields:
                bits.append('mem ' + fields['MEM'])
            if 'RPM' in fields:
                bits.append('fan %s rpm' % fields['RPM'])
            if fields.get('THROTTLE_STATUS') == 'THROTTLED':
                bits.append('!! THROTTLED')
            if bits:
                amd_util = '  '.join(bits)
        else:
            out = os.popen('%s --showuse 2>/dev/null' % path).read()
            if out.strip():
                amd_util = ' '.join(out.split())[:160]
        if amd_util:
            break

    try:
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            stat = 'GPU %s  VRAM %.1f/%.1f GB' % (
                torch.cuda.get_device_name(0), (total - free) / 1e9, total / 1e9)
            return stat + ('  |  ' + amd_util if amd_util else '')
    except Exception:
        pass
    if amd_util:
        return 'GPU ' + amd_util
    return 'GPU stats unavailable (install gpustat for NVIDIA or amd-smi/rocm-smi for AMD)'


def model_state_to_cpu(model_state):
    model_state_cpu = type(model_state)()  # ordered dict
    for key, val in model_state.items():
        model_state_cpu[key] = val.cpu()
    return model_state_cpu


def checkpoint_state(model=None, optimizer=None, epoch=None, it=None):
    optim_state = optimizer.state_dict() if optimizer is not None else None
    if model is not None:
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model_state = model_state_to_cpu(model.module.state_dict())
        else:
            model_state = model.state_dict()
    else:
        model_state = None

    try:
        import pcdet
        version = 'pcdet+' + pcdet.__version__
    except:
        version = 'none'

    return {'epoch': epoch, 'it': it, 'model_state': model_state, 'optimizer_state': optim_state, 'version': version}


def save_checkpoint(state, filename='checkpoint'):
    if False and 'optimizer_state' in state:
        optimizer_state = state['optimizer_state']
        state.pop('optimizer_state', None)
        optimizer_filename = '{}_optim.pth'.format(filename)
        if torch.__version__ >= '1.4':
            torch.save({'optimizer_state': optimizer_state}, optimizer_filename, _use_new_zipfile_serialization=False)
        else:
            torch.save({'optimizer_state': optimizer_state}, optimizer_filename)

    filename = '{}.pth'.format(filename)
    if torch.__version__ >= '1.4':
        torch.save(state, filename, _use_new_zipfile_serialization=False)
    else:
        torch.save(state, filename)


def disable_augmentation_hook(hook_config, dataloader, total_epochs, cur_epoch, cfg, flag, logger):
    """
    This hook turns off the data augmentation during training.
    """
    if hook_config is not None:
        DisableAugmentationHook = hook_config.get('DisableAugmentationHook', None)
        if DisableAugmentationHook is not None:
            num_last_epochs = DisableAugmentationHook.NUM_LAST_EPOCHS
            if (total_epochs - num_last_epochs) <= cur_epoch and not flag:
                DISABLE_AUG_LIST = DisableAugmentationHook.DISABLE_AUG_LIST
                dataset_cfg=cfg.DATA_CONFIG
                logger.info(f'Disable augmentations: {DISABLE_AUG_LIST}')
                dataset_cfg.DATA_AUGMENTOR.DISABLE_AUG_LIST = DISABLE_AUG_LIST
                dataloader._dataset.data_augmentor.disable_augmentation(dataset_cfg.DATA_AUGMENTOR)
                flag = True
    return flag