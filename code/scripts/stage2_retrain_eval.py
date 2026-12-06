"""Evaluate the retrained-from-scratch reference (runs/retrain_sS/best_model.pt) with the same upstream
cifar.evaluate call used for every unlearning method, so the Retrain row of Tables 1-2 comes from the same code path.
Root from LTD_ROOT or the parent of this script's directory; outputs runs/stage2/eval/{test,train}/retrain/seed_S/."""
import os, subprocess, sys
from pathlib import Path
ROOT = Path(os.environ.get("LTD_ROOT", Path(__file__).resolve().parent.parent))
UP = ROOT / "upstream"; LOG = ROOT / "logs" / "stage2"; LOG.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PYTHONPATH=str(UP) + os.pathsep + os.environ.get("PYTHONPATH", ""))
rc_all = 0
for s in range(int(os.environ.get("SEEDS", "5"))):
    for train in (False, True):
        ev = ROOT / "runs/stage2/eval" / ("train" if train else "test") / "retrain" / f"seed_{s}"
        if (ev / "done").exists(): continue
        ev.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "cifar.evaluate", "--output-dir", str(ev), "--save-dir", str(ev), "--dataset-name", "cifar100",
               "--class-to-forget", "25", "--class-fraction-to-forget", "0.5", "--unlearning-method", "retrain",
               "--similarity-source", "full_model", "--device", "cuda", "--seed", str(s),
               "--full-model-path", str(ROOT / f"runs/full_s{s}/best_model.pt"),
               "--unlearned-model-path", str(ROOT / f"runs/retrain_s{s}/best_model.pt"),
               "--retrain-model-paths", str(ROOT / f"runs/retrain_s{s}/best_model.pt")] + (["--test-on-train"] if train else [])
        with open(LOG / f"eval_{'train' if train else 'test'}_retrain_s{s}.log", "w") as f:
            rc = subprocess.call(cmd, cwd=UP, stdout=f, stderr=subprocess.STDOUT, env=env)
        print(f"retrain seed{s} {'train' if train else 'test'} rc={rc}", flush=True)
        if rc == 0: (ev / "done").write_text("ok")
        rc_all |= rc
sys.exit(rc_all)
