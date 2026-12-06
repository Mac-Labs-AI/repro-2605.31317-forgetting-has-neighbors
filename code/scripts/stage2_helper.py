"""Optional second worker for stage 2 phase B (wall-clock only; results are identical).
Waits for runs/stage2/selected.json, then trains and evaluates the selected config for the highest seeds
(default 4 and 3) while stage2.py works upward from seed 0. stage2.py skips any run whose sel_metrics.json and
any evaluation whose done marker already exist, so the two workers never redo each other's work as long as
the helper finishes its seeds before the main driver reaches them (it does, since seed 0 needs no training)."""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage2 as S

def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [helper] {msg}"
    print(line, flush=True)
    with open(S.LOG / "helper.log", "a") as f: f.write(line + "\n")
S.log = log

seeds = [int(x) for x in os.environ.get("HELPER_SEEDS", "4 3").split()]
sp = S.RUNS / "selected.json"
while not sp.exists(): time.sleep(60)
sel = json.loads(sp.read_text()); log(f"helper start seeds={seeds} selected={ {m: (v or {}).get('tag') for m, v in sel.items()} }")
for s in seeds:
    for m in sel:
        if not sel[m]: continue
        if S.run(m, sel[m]["tag"], sel[m]["extra"], s):
            S.evaluate(m, sel[m]["tag"], s, False); S.evaluate(m, sel[m]["tag"], s, True)
log("HELPER_DONE")
