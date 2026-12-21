"""Arm26 launcher with live stage/workload progress and estimated time remaining."""
import argparse
from collections import deque
from pathlib import Path
import os
import queue
import re
import subprocess
import sys
import threading
import time
import webbrowser

ROOT = Path(__file__).resolve().parent
EPISODE_RESULT = re.compile(r"\s(?:completed|failed|crashed)\s(?:True|False|None)(?:\s|$)")
JOB_COUNT = re.compile(r"^\s*(\d+) rollout jobs\s*$")
TRAIN_PROGRESS = re.compile(r"^ARM26_PROGRESS (\d+) (\d+)\s*$")


def hhmmss(seconds):
    if seconds is None:
        return "calculating"
    seconds = max(0, int(seconds + .5))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class Progress:
    def __init__(self, stages, out):
        self.total_weight = sum(stage[2] for stage in stages)
        self.completed_weight = 0
        self.started = time.monotonic()
        self.out = out
        self.is_terminal = sys.stdout.isatty()
        self.last_line_length = 0
        self.last_print = 0
        self.observed = False

    def show(self, label, weight, done, count, stage_start, finished=False):
        elapsed = time.monotonic() - self.started
        fraction = 1 if finished else min(.99, done / max(1, count))
        percent = min(100, 100 * (self.completed_weight + fraction * weight) / self.total_weight)
        if done > 0 or finished:
            self.observed = True
        eta = elapsed * (100 - percent) / percent if percent > 0 and self.observed else None
        stage_elapsed = time.monotonic() - stage_start
        stage_eta = stage_elapsed * (count - done) / done if done > 0 and not finished else (0 if finished else None)
        fill = int(percent / 5)
        bar = "#" * fill + "-" * (20 - fill)
        line = (f"{label} | [{bar}] {percent:5.1f}% | Remaining {100-percent:5.1f}% | "
                f"Elapsed {hhmmss(elapsed)} | ETA {hhmmss(eta)} | "
                f"Total {hhmmss(elapsed+eta if eta is not None else None)} | "
                f"Stage {done}/{count} | Stage ETA {hhmmss(stage_eta)}")
        now = time.monotonic()
        if self.is_terminal:
            print("\r" + line.ljust(self.last_line_length), end="\n" if finished else "", flush=True)
            self.last_line_length = 0 if finished else len(line)
        elif finished or now-self.last_print >= 2:
            print(line, flush=True)
        self.last_print = now

    def run(self, index, stage):
        label, args, weight, kind, expected = stage
        log = self.out / "launcher_logs" / f"{index:02d}_{args[0].split('.')[0]}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        start = time.monotonic()
        proc = subprocess.Popen([sys.executable, "-u", *map(str, args)], cwd=ROOT,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", env=env)
        messages = queue.Queue()
        tail = deque(maxlen=35)
        def reader():
            with log.open("w", encoding="utf-8") as f:
                for line in proc.stdout:
                    f.write(line); f.flush()
                    messages.put(line.rstrip())
            messages.put(None)
        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        done, count = 0, expected
        ended = False
        self.show(label, weight, done, count, start)
        try:
            while not ended:
                try:
                    line = messages.get(timeout=2)
                except queue.Empty:
                    self.show(label, weight, done, count, start)
                    continue
                if line is None:
                    ended = True
                    break
                tail.append(line)
                if kind == "rollout" and (match := JOB_COUNT.match(line)):
                    count = int(match[1])
                if kind in ("collect", "rollout") and EPISODE_RESULT.search(line):
                    done += 1
                if kind == "train" and (match := TRAIN_PROGRESS.match(line)):
                    done, count = map(int, match.groups())
                if time.monotonic()-self.last_print>=2:
                    self.show(label, weight, done, count, start)
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            raise
        finally:
            thread.join(timeout=2)
        if code:
            print(f"\nStage failed: {label}\nLog: {log}", file=sys.stderr)
            print("\n".join(tail), file=sys.stderr)
            raise subprocess.CalledProcessError(code, proc.args)
        self.show(label, weight, count, count, start, finished=True)
        self.completed_weight += weight


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--profile",choices=["pilot","robust","full"],default="pilot")
    p.add_argument("--out",default="runs/new_development")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="cuda")
    p.add_argument("--steps",type=int,default=1200)
    p.add_argument("--mode",choices=["final","ends","all"],default="ends")
    p.add_argument("--heads",nargs="+",type=int,choices=[1,4],default=[1])
    p.add_argument("--seeds",nargs="+",type=int,default=[21,22,23])
    p.add_argument("--controller",choices=["direct","hybrid","both"],default="both")
    p.add_argument("--backup",action="store_true",help="Push verified periodic snapshots using your authenticated Git credentials")
    p.add_argument("--backup-branch",default=None)
    p.add_argument("--reference-probes",action="store_true",help="Optional controlled reference-counterfactual training experiment")
    p.add_argument("--confirm",action="store_true")
    p.add_argument("--no-browser",action="store_true")
    a=p.parse_args()
    if a.steps<1 or a.workers<1:
        p.error("steps and workers must be positive")
    os.chdir(ROOT)
    out=Path(a.out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,"check_cuda.py","--device",a.device,"--out",str(out)],check=True)
    if a.backup:
        from backup_checkpoint import DEFAULT_REMOTE
        os.environ.setdefault("ARM26_BACKUP_REMOTE",DEFAULT_REMOTE)
        import re
        branch=a.backup_branch or "arm26-cw-tracking-v2-"+re.sub(r"[^a-zA-Z0-9_-]", "-",out.name)
        os.environ["ARM26_BACKUP_BRANCH"]=branch
        print("Git backup destination:",os.environ["ARM26_BACKUP_REMOTE"],branch,flush=True)
        subprocess.run([sys.executable,"CHECK_GITHUB.py","--out",str(out),"--branch",branch,"--remote",os.environ["ARM26_BACKUP_REMOTE"]],check=True)
    elif not os.getenv("ARM26_BACKUP_REMOTE"):
        print("Git backup not requested. Add --backup to enable authenticated remote backups.",flush=True)
    counts={"pilot":(8,2,2),"robust":(4,2,2),"full":(24,8,12)}[a.profile]
    teachers=4*sum(counts)
    training=29+8*len(a.seeds)
    test_count=counts[2]
    # The actual count printed by rollout.py overrides these planning estimates.
    per_seed={"final":16,"ends":28,"all":140}[a.mode]*test_count
    n_rollout=per_seed*len(a.seeds)
    # Approximate relative work weights, not claims of exact wall-clock duration.
    stages=[("PID demonstrations",["collect.py","--profile",a.profile,"--out",out,"--workers",a.workers]+(["--confirm"] if a.confirm else []),
             25*teachers/32,"collect",teachers)]
    for h in a.heads:
        stages += [
          (f"NN training ({h} head)",["benchmark.py","--out",out,"--steps",a.steps,"--device",a.device,
           "--heads",h,"--seeds",*a.seeds,"--workers",a.workers]+(["--reference-probes"] if a.reference_probes else []),25*training/45*a.steps/400,"train",training),
        ]
        for controller in (["direct","hybrid"] if a.controller=="both" else [a.controller]):
            stages.append((f"OpenSim {controller} evaluation ({h} head)",["rollout.py","--out",out,"--heads",h,"--workers",a.workers,
                "--mode",a.mode,"--seeds",*a.seeds,"--controller",controller],49*n_rollout/168,"rollout",n_rollout))
        for controller in (["direct","hybrid"] if a.controller=="both" else [a.controller]):
            stages.append(("HTML report "+controller,["report.py","--out",out,"--controller",controller],1,"other",1))
    stages.append(("Checkpoint backup",["backup_checkpoint.py","--out",out],.5,"other",1))
    progress=Progress(stages,out)
    print("Arm26: workload-weighted progress, runtime ETA estimated from observed throughput.",flush=True)
    for i,stage in enumerate(stages,1):
        try:
            progress.run(i,stage)
        except subprocess.CalledProcessError:
            if stage[0]!="Checkpoint backup":raise
            print("WARNING: simulation/report completed but remote backup failed; check backup_status.json and Git authentication.",flush=True)
            progress.completed_weight+=stage[2]
    print(f"COMPLETED 100% | Elapsed {hhmmss(time.monotonic()-progress.started)} | Remaining 00:00:00")
    report_name="report_hybrid.html" if a.controller=="hybrid" else "report.html"
    print(f"Report: {out/report_name}")
    if not a.no_browser:
        webbrowser.open((out/report_name).as_uri())


if __name__=="__main__":
    main()
