"""LTD paper 2605.31317, stage 2: unlearning grid (seed 0) -> B.2 selection -> seeds 0-4 -> upstream evaluation.
Resumable: every step is skipped when its output already exists. Run from the ltd/ directory."""
import itertools, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LTD_ROOT", HERE)).resolve()  # dir holding upstream/, runs/{full,retrain}_s*, logs/
UP = ROOT / "upstream"
PY = sys.executable
C = dict(cls=25, frac=0.5)
COMMON = ["--dataset-name", "cifar100", "--class-to-forget", "25", "--class-fraction-to-forget", "0.5",
          "--unlearning-batch-size", "256", "--weight-decay", "1e-6"]
G = {  # method -> (module, epochs, list of (tag, extra-args))
 "ga":    ("cifar.methods.ga", 5,  [(f"lr{l}", ["--unlearning-lr", l]) for l in ["1e-6", "1e-5", "1e-4", "1e-3", "1e-2"]]),
 "ft":    ("cifar.methods.ft", 20, [(f"lr{l}", ["--unlearning-lr", l]) for l in ["1e-3", "3e-3", "1e-2", "3e-2", "1e-1"]]),
 "rl":    ("cifar.methods.rl", 20, [(f"lr{l}", ["--unlearning-lr", l]) for l in ["1e-3", "3e-3", "1e-2", "3e-2", "1e-1"]]),
 "salun": ("cifar.methods.salun", 20, [(f"lr{l}_m{r}", ["--unlearning-lr", l, "--mask-topk-ratio", r])
                                      for l, r in itertools.product(["1e-3", "1e-2", "1e-1"], ["0.1", "0.5", "0.9"])]),
 "iu":    ("cifar.methods.fisher", 0, [(f"a{x}", ["--alpha", x]) for x in ["1", "2", "5", "10", "20"]]),
 "amun":  ("cifar.methods.amun.amun", 20, [(f"{v}_lr{l}", ["--unlearn-method", v, "--unlearning-lr", l, "--attack", "pgdl2"])
                                          for v, l in itertools.product(["advonly", "amun"], ["1e-3", "1e-2", "1e-1"])]),
 "ltd":   ("cifar.methods.distill.distill_labels", 20, [(f"lr{l}", ["--mode", "distill", "--teacher-type", "resnet8", "--n-support", "1000",
            "--retain-loss-weight", "1", "--forget-loss-weight", "2", "--teacher-accuracy-threshold", "0.99", "--unlearning-lr", l])
            for l in ["1e-6", "1e-5", "1e-4", "1e-3"]]),
}
os.environ["PYTHONPATH"] = str(UP) + os.pathsep + os.environ.get("PYTHONPATH", "")
LOG = ROOT / "logs" / "stage2"; LOG.mkdir(parents=True, exist_ok=True)
RUNS = ROOT / "runs" / "stage2"

def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG / os.environ.get("STAGE2_DRIVER_LOG", "driver.log"), "a") as f: f.write(line + "\n")

def sh(cmd, logfile):
    t = time.time()
    with open(logfile, "w") as f:
        f.write("$ " + " ".join(cmd).replace(str(ROOT), ".") + "\n"); f.flush()
        rc = subprocess.call(cmd, cwd=UP, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"\n# exit={rc} elapsed_s={time.time()-t:.1f}\n")
    return rc

def outdir(m, tag, s): return RUNS / m / tag / "cifar100" / "class_25" / "frac_0.5" / f"seed_{s}"

def run(m, tag, extra, s):
    mod, ep, _ = G[m]
    od = outdir(m, tag, s); model = od / "unlearned_model.pth"
    if (od / "sel_metrics.json").exists(): return True
    cmd = [PY, "-m", mod, "--save-dir", str(RUNS / m / tag), "--model-path", str(ROOT / f"runs/full_s{s}/best_model.pt"),
           "--seed", str(s), *COMMON, *extra]
    if ep: cmd += ["--num-epochs", str(ep)]
    if m in ("rl", "salun"): cmd += ["--momentum", "0.9"]
    if not model.exists():
        log(f"RUN {m} {tag} seed{s}")
        rc = sh(cmd, LOG / f"{m}_{tag}_s{s}.log")
        if rc != 0 or not model.exists():
            log(f"FAIL {m} {tag} seed{s} rc={rc}"); return False
    rc = sh([PY, str(HERE / "stage2_sel_eval.py"), "--model", str(model)], LOG / f"{m}_{tag}_s{s}.sel.log")
    log(f"SEL {m} {tag} seed{s} rc={rc} " + ((od / "sel_metrics.json").read_text().replace("\n", " ") if rc == 0 else ""))
    return rc == 0

def select(m):
    """LTD App. B.2: among configs with affected-class RA > 70% and overall RA > 90%, lowest Df accuracy;
    otherwise highest overall RA."""
    rows = []
    for tag, extra in G[m][2]:
        f = outdir(m, tag, 0) / "sel_metrics.json"
        if f.exists(): rows.append((tag, extra, json.loads(f.read_text())))
    if not rows: return None
    ok = [r for r in rows if r[2]["retain_affected_acc"] > 0.70 and r[2]["retain_acc"] > 0.90]
    best = min(ok, key=lambda r: r[2]["forget_acc"]) if ok else max(rows, key=lambda r: r[2]["retain_acc"])
    return {"tag": best[0], "extra": best[1], "metrics": best[2], "rule": "constrained-min-forget" if ok else "fallback-max-retain",
            "n_configs": len(rows), "n_qualifying": len(ok)}

def evaluate(m, tag, s, train):
    od = outdir(m, tag, s); ev = RUNS / "eval" / ("train" if train else "test") / m / f"seed_{s}"
    if (ev / "done").exists(): return True
    ev.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-m", "cifar.evaluate", "--output-dir", str(ev), "--save-dir", str(ev), "--dataset-name", "cifar100",
           "--class-to-forget", "25", "--class-fraction-to-forget", "0.5", "--unlearning-method", m,
           "--similarity-source", "full_model", "--device", "cuda", "--seed", str(s),
           "--full-model-path", str(ROOT / f"runs/full_s{s}/best_model.pt"),
           "--unlearned-model-path", str(od / "unlearned_model.pth"),
           "--retrain-model-paths", str(ROOT / f"runs/retrain_s{s}/best_model.pt")] + (["--test-on-train"] if train else [])
    log(f"EVAL {m} seed{s} {'train' if train else 'test'}")
    rc = sh(cmd, LOG / f"eval_{'train' if train else 'test'}_{m}_s{s}.log")
    if rc == 0: (ev / "done").write_text("ok")
    else: log(f"FAIL eval {m} seed{s} rc={rc}")
    return rc == 0

if __name__ == "__main__":
    if sys.argv[1:] == ["--select-only"]:   # rebuild selected.json from all seed-0 grids
        (RUNS / "selected.json").write_text(json.dumps({m: select(m) for m in G}, indent=2)); sys.exit(0)
    methods = sys.argv[1:] or list(G)
    log(f"stage2 start methods={methods}")
    for m in methods:                       # phase A: seed-0 grid
        for tag, extra in G[m][2]: run(m, tag, extra, 0)
    sel = {m: select(m) for m in methods}
    sp = ROOT / "runs" / "stage2" / "selected.json"   # merge: one worker per method may run in parallel
    merged = json.loads(sp.read_text()) if sp.exists() else {}
    merged.update(sel); sp.write_text(json.dumps(merged, indent=2))
    log("SELECTED " + json.dumps({m: (v or {}).get("tag") for m, v in sel.items()}))
    for s in range(5):                      # phase B: selected config on all seeds + evaluation
        for m in methods:
            if not sel[m]: continue
            if run(m, sel[m]["tag"], sel[m]["extra"], s):
                evaluate(m, sel[m]["tag"], s, False); evaluate(m, sel[m]["tag"], s, True)
    log("STAGE2_DONE")
