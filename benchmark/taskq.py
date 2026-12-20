"""File-system task queue shared by several GPU jobs.

usage: python3 taskq.py TASKS QDIR     (one worker; CUDA_VISIBLE_DEVICES chooses its GPU)

TASKS has one task per line: id | deps | command. deps is a comma-separated list of files that must
exist, or list:FILE, meaning every case named in FILE has its seq8 and stats outputs. A worker claims
the first runnable task with mkdir, runs it, and writes QDIR/done/<id> with the exit code. It exits
when no task is runnable and none is running.
"""
import os
import subprocess
import sys
import time

BENCH = os.environ.get("WINDSCAPES_DATA", "data")


def ready(dep):
    if dep.startswith("list:"):
        names = open(dep[5:]).read().split()
        return all(os.path.exists(f"{BENCH}/seq8/{n}.h5") and os.path.exists(f"{BENCH}/stats/{n}.h5") for n in names)
    return os.path.exists(dep)


def main():
    tasks_file, q = sys.argv[1], sys.argv[2]
    for d in ("claim", "done", "log"):
        os.makedirs(f"{q}/{d}", exist_ok=True)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    host = os.uname().nodename
    cache = {}
    while True:
        tasks = [[x.strip() for x in l.split("|", 2)] for l in open(tasks_file) if l.strip() and not l.startswith("#")]
        ran = False
        for tid, deps, cmd in tasks:
            if os.path.exists(f"{q}/claim/{tid}"):
                continue
            ok = True
            for d in filter(None, deps.split(",")):
                if not cache.get(d):
                    cache[d] = ready(d)
                ok = ok and cache[d]
            if not ok:
                continue
            try:
                os.mkdir(f"{q}/claim/{tid}")
            except FileExistsError:
                continue
            open(f"{q}/claim/{tid}/who", "w").write(f"{host} gpu {gpu} {time.ctime()}\n")
            t0 = time.time()
            with open(f"{q}/log/{tid}.log", "w") as lf:
                rc = subprocess.call(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT)
            open(f"{q}/done/{tid}", "w").write(f"{rc} {round(time.time() - t0)}\n")
            ran = True
            break
        if ran:
            continue
        running = [t for t, _, _ in tasks if os.path.exists(f"{q}/claim/{t}") and not os.path.exists(f"{q}/done/{t}")]
        pending = [t for t, _, _ in tasks if not os.path.exists(f"{q}/claim/{t}")]
        if not pending or not running and not any_waiting_on_prep(tasks, q):
            return
        time.sleep(60)
        cache = {k: v for k, v in cache.items() if v}


def any_waiting_on_prep(tasks, q):
    """Tasks blocked only on a case list may still become runnable while preprocessing goes on."""
    return any(d.startswith("list:") for t, deps, _ in tasks if not os.path.exists(f"{q}/claim/{t}") for d in deps.split(","))


if __name__ == "__main__":
    main()
