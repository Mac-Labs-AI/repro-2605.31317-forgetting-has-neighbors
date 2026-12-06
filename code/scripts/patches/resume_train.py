"""Add preemption-safe resume to the authors' cifar/retrain/train_resnet56_filtered.py (pinned d8a789f).

Upstream already writes last_model.pt (model, optimizer, scheduler, best_val_acc) and history.json after every
epoch but cannot restart from them. With LTD_RESUME=1 and an existing last_model.pt, the patched script reloads
those states and continues at the next epoch; best_model.pt, history and timing totals carry over. Only the data
order after a restart differs from an uninterrupted run (the DataLoader RNG is not checkpointed upstream).
Usage: python resume_train.py <upstream checkout>   (idempotent)"""
import sys
from pathlib import Path

f = Path(sys.argv[1]) / "cifar/retrain/train_resnet56_filtered.py"
t = f.read_text()
if "LTD_RESUME" in t:
    print("already patched"); sys.exit(0)
anchor = "    global_start = time.perf_counter()\n"
assert t.count(anchor) == 1
resume = '''    start_epoch = 1
    _resume_wall = 0.0
    _last = save_dir / "last_model.pt"
    if os.environ.get("LTD_RESUME") == "1" and _last.exists():
        _ck = torch.load(_last, map_location=device, weights_only=False)
        model.load_state_dict(_ck["model_state_dict"])
        optimizer.load_state_dict(_ck["optimizer_state_dict"])
        scheduler.load_state_dict(_ck["scheduler_state_dict"])
        best_val_acc = _ck["best_val_acc"]
        start_epoch = _ck["epoch"] + 1
        _h = save_dir / "history.json"
        if _h.exists():
            history = [r for r in json.loads(_h.read_text()) if r["epoch"] < start_epoch]
            total_train_time_seconds = sum(r["train_time_seconds"] for r in history)
            total_wall_time_seconds = sum(r["epoch_wall_time_seconds"] for r in history)
            _resume_wall = total_wall_time_seconds
            if history:
                best_epoch = max(history, key=lambda r: r["val_acc"])["epoch"]
        print(f"RESUMED from {_last.name} at epoch {start_epoch}", flush=True)

'''
t = t.replace(anchor, resume + anchor)
loop = "    for epoch in range(1, config.epochs + 1):\n"
assert t.count(loop) == 1
t = t.replace(loop, "    for epoch in range(start_epoch, config.epochs + 1):\n")
# "/ epoch" averages stay correct because history now covers epochs 1..epoch
fut = "from __future__ import annotations\n"
assert t.count(fut) == 1
t = t.replace(fut, fut + "import json\nimport os\n")
end = "    total_runtime = time.perf_counter() - global_start\n"
assert t.count(end) == 1
t = t.replace(end, "    total_runtime = time.perf_counter() - global_start + _resume_wall\n")
f.write_text(t)
print("patched", f)
