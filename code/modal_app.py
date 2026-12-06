"""One-command rerun of arXiv 2605.31317 (Local Teacher Distillation, CIFAR-100 / ResNet-56) on Modal.

    modal run --detach modal_app.py                    # everything: stage 1 -> stage 2 -> retrain eval -> aggregate
    modal run modal_app.py --stage smoke               # 2-epoch training + 1 GA config, for a quick check
    modal volume get ltd-repro-2605-31317 / ./modal_out   # pull runs/logs/results afterwards

Same protocol as run.sh: authors' code pinned at d8a789f, stage 1 = full + retrained ResNet-56 (200 epochs, seeds 0-4),
stage 2 = seed-0 grid over the App. B.2 ranges -> B.2 selection rule -> selected config on seeds 0-4 -> the authors'
cifar.evaluate. Hardware: one NVIDIA A10 (24 GB) per container, 4 CPU cores, 16 GiB RAM.

Preemption safety: every Function is preemptible and is retried by Modal. Stage-1 training resumes from the
per-epoch last_model.pt (scripts/patches/resume_train.py); stage-2 steps are skipped when their outputs exist.
A background thread commits the Volume every 2 minutes, so a preempted container loses at most ~2 minutes.
The orchestrator itself is idempotent, so a restart re-dispatches only unfinished work.
"""
import json, os, subprocess, sys, threading, time
from pathlib import Path
import modal

COMMIT = "d8a789f3ab042f110ef241818c348d238916d8a2"
REPO = "https://github.com/polina-dolgova/local_teacher_distillation"
HERE = Path(__file__).resolve().parent
GPU, CPU, MEM = "A10", 4, 16 * 1024
METHODS = ["ltd", "ga", "ft", "rl", "iu", "salun", "amun"]

image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("uv")
         .add_local_file(str(HERE / "env/requirements.lock.txt"), "/opt/requirements.lock.txt", copy=True)
         .run_commands("uv pip install --system -q -r /opt/requirements.lock.txt --index-strategy unsafe-best-match "
                       "--extra-index-url https://download.pytorch.org/whl/cu128")
         .add_local_file(str(HERE / "scripts/patches/resume_train.py"), "/opt/resume_train.py", copy=True)
         .run_commands(f"git clone -q {REPO} /work/upstream && git -C /work/upstream checkout -q {COMMIT}",
                       "python /opt/resume_train.py /work/upstream",
                       # CIFAR-100 and the torch.hub ResNet-56 definition are baked into the image (no runtime download)
                       "cd /work/upstream && python -c \"import torchvision as tv; tv.datasets.CIFAR100('./data', train=True, download=True); "
                       "tv.datasets.CIFAR100('./data', train=False, download=True)\"",
                       "python -c \"import torch; torch.hub.load('chenyaofo/pytorch-cifar-models', 'cifar100_resnet56', pretrained=False, trust_repo=True)\"",
                       "git -C /root/.cache/torch/hub/chenyaofo_pytorch-cifar-models_master log -1 --format=%H > /opt/hub_commit.txt || true",
                       "ln -s /vol/runs /work/runs && ln -s /vol/logs /work/logs")
         .env({"PYTHONUNBUFFERED": "1", "LTD_ROOT": "/work", "LTD_RESUME": "1"})
         .add_local_dir(str(HERE / "scripts"), "/work/scripts"))
vol = modal.Volume.from_name("ltd-repro-2605-31317", create_if_missing=True)
app = modal.App("ltd-repro-2605-31317", image=image)
# The workspace has a 10-GPU concurrency cap shared by several reproductions; this paper uses at most 2 GPUs at once
# (stage 1, stage 2 and finalize run one after another, each capped at MAX_GPUS containers; the rest queue).
MAX_GPUS = int(os.environ.get("LTD_MAX_GPUS", "2"))
FN = dict(gpu=GPU, cpu=CPU, memory=MEM, volumes={"/vol": vol}, retries=modal.Retries(max_retries=4, initial_delay=10.0),
          max_containers=MAX_GPUS)


def _committer(stop):
    while not stop.wait(120):
        try: vol.commit()
        except Exception as e: print("commit failed:", e, flush=True)


def _run(cmd, log, env=None):
    Path("/vol/runs").mkdir(exist_ok=True); Path("/vol/logs").mkdir(exist_ok=True)
    stop = threading.Event(); th = threading.Thread(target=_committer, args=(stop,), daemon=True); th.start()
    t0 = time.time()
    try:
        with open(log, "a") as f:
            f.write(f"\n# start {time.strftime('%Y-%m-%d %H:%M:%S')} (Modal {GPU})\n"); f.flush()
            rc = subprocess.call(cmd, cwd="/work/upstream", stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
            f.write(f"# exit={rc} elapsed_s={time.time()-t0:.1f}\n")
    finally:
        stop.set(); vol.commit()
    return rc, time.time() - t0


@app.function(**FN, timeout=4 * 3600)
def train(kind: str, seed: int, epochs: int = 200):
    vol.reload()
    out = f"/work/runs/{kind}_s{seed}" if epochs == 200 else f"/work/runs/smoke/{kind}_s{seed}"
    if Path(out, "summary.json").exists():
        return {"run": f"{kind}_s{seed}", "skipped": True, "seconds": 0}
    frac = "0.5" if kind == "retrain" else "0.0"
    Path("/vol/logs/stage1").mkdir(parents=True, exist_ok=True)
    rc, sec = _run([sys.executable, "-m", "cifar.retrain.train_resnet56_filtered", "--save-dir", out, "--data-root", "./data",
                    "--dataset-name", "cifar100", "--class-to-forget", "25", "--class-fraction-to-forget", frac,
                    "--nesterov", "--device", "cuda", "--seed", str(seed), "--epochs", str(epochs)],
                   f"/vol/logs/stage1/{kind}_s{seed}{'' if epochs == 200 else '_smoke'}.log")
    if rc: raise RuntimeError(f"train {kind} s{seed} rc={rc}")
    return {"run": f"{kind}_s{seed}", "rc": rc, "seconds": sec}


@app.function(**FN, timeout=8 * 3600)
def stage2(method: str):
    vol.reload()
    rc, sec = _run([sys.executable, "/work/scripts/stage2.py", method], f"/vol/logs/stage2_worker_{method}.log",
                   env={"STAGE2_DRIVER_LOG": f"driver_{method}.log"})
    return {"method": method, "rc": rc, "seconds": sec}


@app.function(**FN, timeout=2 * 3600)
def finalize():
    vol.reload()
    rc1, s1 = _run([sys.executable, "/work/scripts/stage2.py", "--select-only"], "/vol/logs/finalize.log")
    rc2, s2 = _run([sys.executable, "/work/scripts/stage2_retrain_eval.py"], "/vol/logs/finalize.log")
    Path("/vol/results").mkdir(exist_ok=True)
    rc3, s3 = _run([sys.executable, "/work/scripts/aggregate.py", "--root", "/work", "--out", "/vol/results/tables_measured.json"],
                   "/vol/logs/finalize.log")
    Path("/vol/results/hub_commit.txt").write_text(Path("/opt/hub_commit.txt").read_text() if Path("/opt/hub_commit.txt").exists() else "")
    vol.commit()
    return {"rc": [rc1, rc2, rc3], "seconds": s1 + s2 + s3}


@app.function(cpu=0.25, memory=512, volumes={"/vol": vol}, timeout=20 * 3600, retries=modal.Retries(max_retries=3))
def orchestrate(stage: str = "all"):
    """Idempotent driver: every step skips finished work, so a restart only redoes what is missing."""
    rec = {"stage": stage, "t0": time.time()}
    if stage == "smoke":
        rec["train"] = train.remote("full", 0, 2)
        return rec
    rec["stage1"] = list(train.starmap([(k, s) for s in range(5) for k in ("full", "retrain")], return_exceptions=True))
    rec["stage2"] = list(stage2.map(METHODS, return_exceptions=True))
    rec["finalize"] = finalize.remote()
    rec["t1"] = time.time()
    vol.reload(); Path("/vol/results").mkdir(exist_ok=True)
    Path("/vol/results/modal_run.json").write_text(json.dumps(rec, indent=1, default=str)); vol.commit()
    return rec


@app.function(cpu=0.25, memory=512, volumes={"/vol": vol}, timeout=8 * 3600, retries=modal.Retries(max_retries=3))
def salun_orchestrate():
    """Finish the SalUn Table-1 row: complete the seed-0 App. B.2 grid, re-select, train seeds 0-4, evaluate, aggregate.

    Resumable: stage2.py skips finished configs. finalize() rebuilds selected.json, skips existing retrain eval, and writes tables_measured.json.
    Intended to run with LTD_MAX_GPUS=1 (one preemptible A10) under the $5 SalUn cap.
    """
    rec = {"stage": "salun_finish", "t0": time.time()}
    rec["stage2"] = stage2.remote("salun")
    rec["finalize"] = finalize.remote()
    rec["t1"] = time.time()
    vol.reload()
    Path("/vol/results").mkdir(exist_ok=True)
    Path("/vol/results/salun_run.json").write_text(json.dumps(rec, indent=1, default=str))
    vol.commit()
    return rec


@app.local_entrypoint()
def salun_finish():
    """Launch only SalUn finish + aggregate. Use: LTD_MAX_GPUS=1 modal run --detach modal_app.py::salun_finish"""
    call = salun_orchestrate.spawn()
    print("salun_orchestrator call:", call.object_id, flush=True)
    # Do not call .get() here: --detach keeps the spawned run alive; a local watcher polls billing and the volume.


@app.local_entrypoint()
def main(stage: str = "all"):
    call = orchestrate.spawn(stage)
    print("orchestrator call:", call.object_id, flush=True)
    print(json.dumps(call.get(), indent=1, default=str))
