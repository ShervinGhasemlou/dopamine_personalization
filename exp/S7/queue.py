"""GPU-memory-aware job queue for S7 (single GPU). Each job = one shard of run_ctx; failed jobs (e.g. OOM) are requeued
(run_ctx is resumable). python -m exp.S7.queue --gpu 4 --max-jobs 10 --mem-cap 120000 --jobs jobs.txt
jobs.txt: one run_ctx argument string per line."""
import argparse, subprocess, time, os, shlex

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", default="4"); ap.add_argument("--max-jobs", type=int, default=10)
ap.add_argument("--mem-cap", type=int, default=120000); ap.add_argument("--jobs", required=True)
ap.add_argument("--log-dir", required=True); ap.add_argument("--module", default="exp.S7.run_ctx"); ap.add_argument("--max-tries", type=int, default=6)
a = ap.parse_args()
os.makedirs(a.log_dir, exist_ok=True)
todo = [(i, l.strip(), 0) for i, l in enumerate(open(a.jobs)) if l.strip() and not l.startswith("#")]
run = {}
env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)
def mem():
    return int(subprocess.check_output(["nvidia-smi", "-i", a.gpu, "--query-gpu=memory.used",
                                        "--format=csv,noheader,nounits"]).split()[0])
while todo or run:
    for i, (p, args, tries, f) in list(run.items()):
        rc = p.poll()
        if rc is None: continue
        f.close(); del run[i]
        print(time.strftime("%H:%M:%S"), "job", i, "rc", rc, "try", tries, flush=True)
        if rc != 0 and tries + 1 < a.max_tries: todo.append((i, args, tries + 1))
    if todo and len(run) < a.max_jobs and mem() < a.mem_cap:
        i, args, tries = todo.pop(0)
        f = open(f"{a.log_dir}/job{i:02d}_try{tries}.log", "w")
        p = subprocess.Popen(["python", "-m", a.module] + shlex.split(args), stdout=f, stderr=subprocess.STDOUT, env=env)
        run[i] = (p, args, tries, f)
        print(time.strftime("%H:%M:%S"), "start", i, args, flush=True)
        time.sleep(90)  # let it allocate before checking memory again
        continue
    time.sleep(30)
print("ALL DONE", flush=True)
