"""Train several models at once, one job per GPU, and stop before a time limit.

    python -m src.run_queue --data data --out results --gpus 2 --hours 7

Finished folds are kept, so running it again continues where it stopped.
"""

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .train_deep import OUT_OF_TIME

# The 20-subject comparison first, then all 78 subjects, then both datasets combined
JOBS = [
    ("attnsleep", "cv_sleepedf20"),
    ("attnsleep", "cv_isruc"),
    ("attnsleep", "sleepedf20_to_isruc"),
    ("cnn", "cv_sleepedf20"),
    ("cnn", "cv_isruc"),
    ("cnn", "sleepedf20_to_isruc"),
    ("attnsleep", "cv_sleepedf78"),
    ("attnsleep", "sleepedf78_to_isruc"),
    ("cnn", "cv_sleepedf78"),
    ("cnn", "sleepedf78_to_isruc"),
    ("cnn", "combined"),
    ("attnsleep", "combined"),
]


def last_line(path):
    lines = path.read_text(errors="replace").strip().splitlines() if path.exists() else []
    return lines[-1].strip() if lines else "starting"


def run_jobs(jobs, data, out, gpus, hours, extra=(), report_every=300):
    """Returns {job: "done", "out of time" or "failed"}."""
    deadline = time.time() + hours * 3600
    logs = Path(out) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    waiting, running, status, lock = list(jobs), {}, {}, threading.Lock()

    def worker(gpu):
        while True:
            with lock:
                if not waiting:
                    return
                job = waiting.pop(0)
                log = logs / f"{job[0]}_{job[1]}.txt"
                running[gpu] = (job, log)
            left = max(0, deadline - time.time()) / 3600
            with log.open("w") as f:
                code = subprocess.run(
                    [sys.executable, "-m", "src.train_deep", *job, "--data", str(data),
                     "--out", str(out), "--hours", f"{left:.6f}", *extra],
                    stdout=f, stderr=subprocess.STDOUT,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
                ).returncode
            with lock:
                running.pop(gpu)
                status[job] = {0: "done", OUT_OF_TIME: "out of time"}.get(code, "failed")
            print(f"[GPU {gpu}] {' '.join(job)}: {status[job]} | {last_line(log)}", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(gpus)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        until = time.time() + report_every
        for t in threads:
            t.join(max(0, until - time.time()))
        with lock:
            now = dict(running)
        for gpu, (job, log) in sorted(now.items()):
            print(f"{time.strftime('%H:%M')} [GPU {gpu}] {' '.join(job)} | {last_line(log)}", flush=True)
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--hours", type=float, default=7)
    args = ap.parse_args()
    status = run_jobs(JOBS, args.data, args.out, args.gpus, args.hours)
    print("\nSummary")
    for job in JOBS:
        print(f"  {' '.join(job):32s} {status[job]}")
        if status[job] == "failed":
            log = Path(args.out) / "logs" / f"{job[0]}_{job[1]}.txt"
            print("    " + "\n    ".join(log.read_text(errors="replace").splitlines()[-15:]))


if __name__ == "__main__":
    main()
