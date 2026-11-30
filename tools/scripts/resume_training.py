#!/usr/bin/env python3
"""Resume the most recently stopped pcdet training run.

`train.py` already resumes automatically from the newest checkpoint in the run's
`ckpt/` directory — this script just reconstructs the launch command for you, so
you don't have to remember the epoch count, batch size, or the thread-limit env
vars.

It finds the newest run under `output/`, reads that run's saved config (never
the current yaml on disk, which may have been edited since), and relaunches with
the same `--batch_size`, `--epochs`, `--workers` and `--extra_tag`.

Works both on the host and through Docker:
    python tools/scripts/resume_training.py                    # inside the container
    python tools/scripts/resume_training.py --container NAME   # drive a docker container
    python tools/scripts/resume_training.py --container ''     # force local, no docker

Options:
    --extra_tag TAG    resume a specific run (default: newest)
    --workers N        override the worker count
    --epochs N         override the target epoch count
    --batch_size N     override the batch size
    --eval_every N     evaluate every N epochs during training (default 5)
    --foreground       run attached instead of backgrounding with nohup
    --dry-run          print the command, start nothing
"""
import argparse
import os
import shlex
import subprocess
import sys

DEFAULT_CONTAINER = 'openpcdet-rocm'
CONTAINER_REPO = '/workspace/OpenPCDet'

# Thread caps must be set in the environment before Python/numba/OpenBLAS import
# anything. Setting them inside worker_init_fn does NOT work, and calling
# torch.set_num_threads() there deadlocks ROCm (see
# ai_skills/pytorch-training-debugging.md).
THREAD_ENV = ('OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 '
              'NUMEXPR_NUM_THREADS=2')


def sh(cmd, container):
    """Run a shell command locally, or inside `container` when one is given."""
    if container:
        return subprocess.run(['docker', 'exec', container, 'bash', '-lc', cmd],
                              capture_output=True, text=True)
    return subprocess.run(['bash', '-lc', cmd], capture_output=True, text=True)


def container_running(container):
    out = subprocess.run(
        ['docker', 'ps', '--filter', 'name=^%s$' % container, '--format', '{{.Names}}'],
        capture_output=True, text=True).stdout.strip()
    return out == container


def detect_container():
    """Return the ROCm container name if it is running, else None (local mode)."""
    try:
        out = subprocess.run(['docker', 'ps', '--format', '{{.Names}}'],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    return DEFAULT_CONTAINER if DEFAULT_CONTAINER in out.split() else None


def find_runs(container, repo):
    """Return run dirs, newest first, that contain checkpoints."""
    out = sh(
        "find %s/output -type d -name ckpt -printf '%%T@ %%h\\n' 2>/dev/null | sort -rn"
        % repo, container).stdout
    runs = []
    for line in out.splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        path = parts[1].strip()
        # only runs that actually have checkpoints (they live in <run>/ckpt/)
        has = sh("ls %s/ckpt/*.pth >/dev/null 2>&1 && echo yes" % path,
                 container).stdout.strip()
        if has == 'yes':
            runs.append(path)
    return runs


def newest_ckpt(container, run_dir):
    out = sh("ls -v %s/ckpt/*.pth 2>/dev/null | tail -1" % run_dir,
             container).stdout.strip()
    return out


def read_run_config(container, run_dir):
    """Parse the run's saved yaml for epochs/batch size; fall back to defaults."""
    cfg_path = sh("ls %s/*.yaml 2>/dev/null | head -1" % run_dir, container).stdout.strip()
    info = {'epochs': 80, 'batch_size': 4, 'cfg_name': None}
    if not cfg_path:
        return info
    text = sh("cat %s" % cfg_path, container).stdout
    info['cfg_name'] = cfg_path.split('/')[-1]
    for line in text.splitlines():
        s = line.strip()
        if s.startswith('NUM_EPOCHS:'):
            try:
                info['epochs'] = int(s.split(':')[1])
            except ValueError:
                pass
        elif s.startswith('BATCH_SIZE_PER_GPU:'):
            try:
                info['batch_size'] = int(s.split(':')[1])
            except ValueError:
                pass
    return info


def run_is_active(container):
    """True if a pcdet train.py is running.

    Uses ps + a bracket trick so the check command itself (which contains the
    literal string "train.py") cannot match. `pgrep -f train.py` matches its own
    shell, which made this report a phantom active run.
    """
    out = sh("ps -eo args 2>/dev/null | grep -c '[t]rain\\.py --cfg_file'",
             container).stdout.strip()
    try:
        return int(out) > 0
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--container', default=None,
                    help='docker container to drive; omitted = auto-detect, '
                         "pass '' to force local")
    ap.add_argument('--extra_tag', default=None,
                    help='resume this specific run instead of the newest')
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--batch_size', type=int, default=None)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--eval_every', type=int, default=5)
    ap.add_argument('--no_amp', action='store_true', default=True,
                    help='keep AMP off (default)')
    ap.add_argument('--foreground', action='store_true',
                    help='run attached instead of backgrounding with nohup')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    # '' = force local; None = auto-detect
    if args.container == '':
        container = None
    elif args.container:
        container = args.container
        if not container_running(container):
            print('container %r is not running. start it first:' % container)
            print('  docker start %s' % container)
            return 1
    else:
        container = detect_container()

    # This file lives in tools/scripts/, so the repo root is two levels up
    # from its directory. Derive both levels explicitly rather than chaining a
    # fixed number of dirname() calls, which silently pointed at tools/ after
    # the script was moved.
    _here = os.path.dirname(os.path.abspath(__file__))       # tools/scripts
    _tools = os.path.dirname(_here)                          # tools
    repo = CONTAINER_REPO if container else os.path.dirname(_tools)
    tools_dir = os.path.join(repo, 'tools')

    if run_is_active(container):
        print('a training run is already active; stop it first with:')
        print('  python tools/scripts/stop_training.py')
        return 1

    runs = find_runs(container, repo)
    if not runs:
        print('no runs with checkpoints found under %s/output' % repo)
        return 1

    if args.extra_tag:
        runs = [r for r in runs if r.rstrip('/').endswith('/' + args.extra_tag)]
        if not runs:
            print('no run found with extra_tag %r' % args.extra_tag)
            return 1

    run_dir = runs[0]
    tag = run_dir.rstrip('/').split('/')[-1]
    model = run_dir.rstrip('/').split('/')[-2]
    group = run_dir.rstrip('/').split('/')[-3]

    ckpt = newest_ckpt(container, run_dir)
    info = read_run_config(container, run_dir)

    if not ckpt:
        print('run %r has no checkpoints to resume from' % tag)
        return 1

    ckpt_epoch = ckpt.split('checkpoint_epoch_')[-1].replace('.pth', '')
    cfg_file = 'cfgs/%s/%s' % (group, info['cfg_name'] or (model + '.yaml'))

    # Sanity: the config referenced must exist in the repo.
    exists = sh("test -f %s/%s && echo yes" % (tools_dir, cfg_file),
                container).stdout.strip()
    if exists != 'yes':
        print('WARNING: %s not found in the repo; falling back to %s.yaml'
              % (cfg_file, model))
        cfg_file = 'cfgs/%s/%s.yaml' % (group, model)

    epochs = args.epochs or info['epochs']
    batch = args.batch_size or info['batch_size']
    workers = args.workers if args.workers is not None else 4

    # Guard: resuming means re-running epochs from ckpt_epoch to --epochs.
    try:
        if epochs <= int(ckpt_epoch):
            print('checkpoint is at epoch %s but --epochs is %d: nothing to do.'
                  % (ckpt_epoch, epochs))
            print('pass --epochs %d to keep training.' % (int(ckpt_epoch) + 1))
            return 1
    except ValueError:
        pass

    train_cmd = (
        'cd {tools} && {env} PYTHONPATH={root} python3 -W ignore train.py '
        '--cfg_file {cfg} --batch_size {bs} --epochs {ep} --workers {wk} '
        '--eval_every {ee} --extra_tag {tag}'
    ).format(tools=tools_dir, env=THREAD_ENV, root=repo, cfg=cfg_file,
             bs=batch, ep=epochs, wk=workers, ee=args.eval_every, tag=tag)

    log_file = ('/tmp/pp_resume_%s.log' % tag) if container else (
        os.path.join(repo, 'output', '_resume_%s.log' % tag))
    print('resuming run:')
    print('  run dir   : %s' % run_dir)
    print('  checkpoint: %s (epoch %s)' % (ckpt.split('/')[-1], ckpt_epoch))
    print('  config    : %s' % cfg_file)
    print('  epochs    : %s -> %d' % (ckpt_epoch, epochs))
    print('  workers   : %d (thread caps via env)' % workers)
    print('  log       : %s (in container)' % log_file)

    if args.dry_run:
        print('\ncommand:\n  %s' % train_cmd)
        print('\n--dry-run: not started')
        return 0

    if args.foreground:
        print('\nstarting in foreground (Ctrl-C stops it)\n')
        if container:
            rc = subprocess.call(['docker', 'exec', '-it', container,
                                  'bash', '-lc', train_cmd])
        else:
            rc = subprocess.call(['bash', '-lc', train_cmd])
        return rc

    # nohup only accepts a simple command ("nohup cd ... && x" fails with
    # "failed to run command 'cd'"), so keep the `cd` outside nohup.
    full = 'nohup bash -lc %s > %s 2>&1 &' % (
        shlex.quote(train_cmd), log_file)
    sh(full, container)

    # Confirm it actually started rather than silently dying. It takes ~20s to
    # build the dataloader and print the first line, so wait generously and
    # treat "log has content" as success too (the process may briefly not match
    # the ps pattern while spawning).
    import time
    started = False
    for _ in range(60):
        time.sleep(1)
        if run_is_active(container):
            started = True
            break
        size = sh("stat -c %%s %s 2>/dev/null || echo 0" % log_file,
                  container).stdout.strip()
        try:
            if int(size) > 0:
                started = True
                break
        except ValueError:
            pass
    if not started:
        print('FAILED to start; last lines of the log:')
        print(sh('tail -20 %s' % log_file, container).stdout)
        return 1

    # Wait for the first training line so the user sees real progress.
    for _ in range(120):
        time.sleep(2)
        # Log format: "Train: epoch  12/80  iter  227/928 ...". Match the
        # epoch pair; tolerant of the old "Train: 12/80 (15%)" form too.
        line = sh("grep -oE 'Train: epoch +[0-9]+/[0-9]+' %s 2>/dev/null | tail -1"
                  % log_file, container).stdout.strip()
        if line:
            print('first progress: %s' % line)
            break

    print('\nstarted in background. follow it with:')
    if container:
        print('  docker exec %s tail -f %s' % (container, log_file))
    else:
        print('  tail -f %s' % log_file)
    return 0


if __name__ == '__main__':
    sys.exit(main())
