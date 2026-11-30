#!/usr/bin/env python3
"""Stop the latest ongoing pcdet training run.

Terminates the whole process tree of the newest `train.py` invocation, including
its DataLoader worker processes. A plain `pkill -f train.py` leaves workers
behind, and those orphans keep holding GPU memory and dataset pages (which
caused an OOM in this project).

A checkpoint is written at the end of every epoch by default, so stopping is
safe: the newest file in `<run>/ckpt/` is the resume point (see
`resume_training.py`).

Works both on the host and through Docker:
    python tools/scripts/stop_training.py                 # inside the ROCm container
    python tools/scripts/stop_training.py --container NAME  # drive a docker container
    python tools/scripts/stop_training.py --container ''    # force local, no docker

Other options:
    --dry-run            show what would be stopped, change nothing
    --timeout SECONDS    grace period after SIGTERM before SIGKILL (default 20)
"""
import argparse
import os
import re
import subprocess
import sys

DEFAULT_CONTAINER = 'openpcdet-rocm'
# Where the repo lives inside the container (mount point of the ROCm image).
CONTAINER_REPO = '/workspace/OpenPCDet'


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
    """Default to the ROCm container if it is up, else run locally.

    Returns None for local mode, so the script also works on a bare-metal
    install with no Docker at all.
    """
    try:
        out = subprocess.run(['docker', 'ps', '--format', '{{.Names}}'],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    names = out.split()
    for candidate in (DEFAULT_CONTAINER,):
        if candidate in names:
            return candidate
    return None


def find_train_processes(container):
    """Return [(pid, ppid, etimes, cmdline)] for pcdet train.py processes."""
    out = sh(
        # bracket trick: the grep pattern itself must not match this command
        "ps -eo pid,ppid,etimes,args 2>/dev/null | grep '[t]rain\\.py'",
        container
    ).stdout

    procs = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        pid, ppid, etimes, args = parts
        if 'train.py' not in args or 'stop_training' in args:
            continue
        try:
            procs.append((int(pid), int(ppid), int(etimes), args.strip()))
        except ValueError:
            continue
    return procs


def describe(procs):
    """Pick the main (oldest train.py) process and list its workers."""
    if not procs:
        return None, []
    # The launcher (bash -lc ... train.py) and the python main differ; group by
    # ancestry so we stop the whole tree from one root.
    by_pid = {p[0]: p for p in procs}
    roots = []
    for pid, ppid, etimes, args in procs:
        # walk up to the topmost process that is still a train.py invocation
        cur, guard = pid, 0
        while cur in by_pid and guard < 10:
            nxt = by_pid[cur][1]
            if nxt in by_pid:
                cur = nxt
            else:
                break
            guard += 1
        roots.append(cur)
    roots = sorted(set(roots))
    main = min(roots, key=lambda p: by_pid[p][2])  # largest etimes = oldest
    return main, procs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--container', default=None,
                    help='docker container to drive; omitted = auto-detect, '
                         "pass '' to force local")
    ap.add_argument('--timeout', type=int, default=20,
                    help='seconds to wait after SIGTERM before SIGKILL')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    # '' means "local, do not touch docker". None means auto-detect.
    if args.container == '':
        container = None
    elif args.container:
        container = args.container
        if not container_running(container):
            print('container %r is not running' % container)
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

    where = 'container %r' % container if container else 'this machine'
    procs = find_train_processes(container)
    if not procs:
        print('no ongoing training found in %s' % where)
        return 0

    main_pid, _ = describe(procs)
    cmdline = next(p[3] for p in procs if p[0] == main_pid)

    # Extract the run identity so the user knows what was stopped.
    extra_tag = re.search(r'--extra_tag\s+(\S+)', cmdline)
    cfg_file = re.search(r'--cfg_file\s+(\S+)', cmdline)
    print('found training in %s:' % where)
    print('  main pid : %d' % main_pid)
    print('  cfg      : %s' % (cfg_file.group(1) if cfg_file else '?'))
    print('  extra_tag: %s' % (extra_tag.group(1) if extra_tag else '?'))
    print('  processes: %d (main + %d workers)' % (len(procs), len(procs) - 1))

    # Report the last completed epoch so the user knows where it will resume.
    tag = extra_tag.group(1) if extra_tag else 'default'
    ckpt_out = sh(
        "ls -v %s/output/*/*/%s/ckpt/*.pth 2>/dev/null | tail -1" % (repo, tag),
        container).stdout.strip()
    if ckpt_out:
        print('  newest checkpoint: %s' % ckpt_out.split('/')[-1])

    if args.dry_run:
        print('\n--dry-run: nothing stopped')
        return 0

    print('\nstopping (SIGTERM, then SIGKILL after %ds)...' % args.timeout)
    # Stop the whole tree, newest first so churning workers cannot respawn work.
    pids = [p[0] for p in procs]
    sh('kill -TERM %s 2>/dev/null; true' % ' '.join(map(str, pids)), container)

    import time
    for _ in range(args.timeout):
        time.sleep(1)
        if not find_train_processes(container):
            break

    remaining = find_train_processes(container)
    if remaining:
        sh('kill -KILL %s 2>/dev/null; true' % ' '.join(str(p[0]) for p in remaining),
           container)
        time.sleep(2)
        remaining = find_train_processes(container)

    if remaining:
        print('FAILED: %d process(es) still alive' % len(remaining))
        for p in remaining:
            print('  pid %d: %s' % (p[0], p[3][:80]))
        return 1

    print('stopped. all training processes are gone.')
    if ckpt_out:
        print('resume with: python tools/scripts/resume_training.py --extra_tag %s' % tag)
    else:
        print('resume with: python tools/scripts/resume_training.py')
    return 0


if __name__ == '__main__':
    sys.exit(main())
