"""Tables 1-2 of LTD (arXiv 2605.31317) from raw upstream evaluation outputs.

Reads runs/stage2/eval/{test,train}/<method>/seed_S/**/config.json written by upstream `cifar.evaluate`, plus the
per-run accuracies.json (RTE) and runs/stage2/selected.json. Metric definitions follow upstream
cifar/src/visualization/get_statistics.py: UA = Df accuracy, RA = retain accuracy (train), TA = test accuracy,
MIA = SVC-MIA "confidence" (upstream reads svc_mia["unlearn"]["confidence"], but evaluate writes a flat dict, so we
read svc_mia["confidence"]). Affected-class: RA_aff / TA_aff = retain-subset-of-class-25 accuracy on train / test.
Avg. Gap = mean |method - Retrain| over UA, RA, TA, MIA (Table 1) or RA_aff, UA_aff, TA_aff (Table 2), using our
own Retrain row. Standard deviation is the population std, as in get_statistics._std."""
import argparse, glob, json, math
from pathlib import Path

REPORTED_T1 = {  # Table 1 (UA, RA, TA, MIA, Avg. Gap, RTE s, A100)
    "retrain": (47.4, 99.9, 72.1, 71.3, 0.0, 1558.9), "rl": (73.2, 94.6, 67.9, 84.9, 12.2, 154.4),
    "ft": (79.0, 94.1, 67.6, 28.6, 21.2, 158.6), "ga": (68.6, 98.6, 69.6, 65.7, 7.7, 1.8),
    "iu": (70.6, 99.6, 71.5, 69.1, 6.6, 29.8), "salun": (67.2, 94.3, 67.9, 84.0, 10.6, 361.1),
    "amun": (67.4, 94.3, 72.6, 45.3, 13.0, 171.0), "ltd": (53.4, 99.4, 70.8, 69.4, 2.4, 226.5)}
REPORTED_T2 = {  # Table 2 (RA_aff, UA_aff, TA_aff, Avg. Gap)
    "retrain": (99.7, 47.4, 49.6, 0.0), "rl": (88.2, 73.2, 50.2, 12.6), "ft": (95.2, 79.0, 58.6, 15.0),
    "ga": (66.6, 68.6, 31.0, 24.3), "iu": (74.6, 70.6, 32.0, 21.9), "salun": (81.2, 67.2, 43.0, 15.0),
    "amun": (87.0, 67.4, 54.4, 12.4), "ltd": (97.4, 53.4, 43.0, 4.9)}
ORDER = ["retrain", "rl", "ft", "ga", "iu", "salun", "amun", "ltd"]

def mean(v): return sum(v) / len(v) if v else None
def std(v):
    if not v: return None
    m = mean(v); return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))

def one(path_glob):
    f = sorted(glob.glob(path_glob, recursive=True))
    return json.load(open(f[-1])) if f else None

def per_seed(root, m, s, sel):
    tr = one(f"{root}/runs/stage2/eval/train/{m}/seed_{s}/**/config.json")
    te = one(f"{root}/runs/stage2/eval/test/{m}/seed_{s}/**/config.json")
    if not (tr and te): return None
    r = {"UA": 100 * tr["metrics"]["forget_accuracy"]["after_unlearning"],
         "RA": 100 * tr["metrics"]["retain_accuracy"]["after_unlearning"],
         "TA": 100 * te["metrics"]["retain_accuracy"]["after_unlearning"],
         "MIA": float(tr["svc_mia"]["confidence"]),
         "RA_aff": 100 * tr["metrics"]["retain_subset_true_label_equals_forget_class"]["unlearn"],
         "TA_aff": 100 * te["metrics"]["retain_subset_true_label_equals_forget_class"]["unlearn"]}
    r["UA_aff"] = r["UA"]
    if m == "retrain":
        sm = Path(root) / f"runs/retrain_s{s}/summary.json"
        r["RTE"] = json.load(open(sm))["train_time_seconds_excluding_metrics"] if sm.exists() else None
    elif sel.get(m):
        acc = Path(root) / f"runs/stage2/{m}/{sel[m]['tag']}/cifar100/class_25/frac_0.5/seed_{s}/accuracies.json"
        r["RTE"] = json.load(open(acc)).get("rte") if acc.exists() else None
    return r

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    sp = Path(a.root) / "runs/stage2/selected.json"; sel = json.load(open(sp)) if sp.exists() else {}
    rows = {}
    for m in ORDER:
        seeds = {s: per_seed(a.root, m, s, sel) for s in range(a.seeds)}
        seeds = {s: v for s, v in seeds.items() if v}
        if not seeds: continue
        keys = ["UA", "RA", "TA", "MIA", "RA_aff", "UA_aff", "TA_aff", "RTE"]
        rows[m] = {"n_seeds": len(seeds), "seeds": sorted(seeds),
                   "config": (sel.get(m) or {}).get("tag") if m != "retrain" else "from scratch, 200 epochs",
                   "selection_rule": (sel.get(m) or {}).get("rule"),
                   **{k: {"mean": mean([v[k] for v in seeds.values() if v.get(k) is not None]),
                          "std": std([v[k] for v in seeds.values() if v.get(k) is not None]),
                          "values": [v.get(k) for v in seeds.values()]} for k in keys}}
    if "retrain" in rows:
        R = rows["retrain"]
        for m, r in rows.items():
            r["avg_gap_t1"] = mean([abs(r[k]["mean"] - R[k]["mean"]) for k in ("UA", "RA", "TA", "MIA")])
            r["avg_gap_t2"] = mean([abs(r[k]["mean"] - R[k]["mean"]) for k in ("RA_aff", "UA_aff", "TA_aff")])
    out = {"paper": "2605.31317", "source": "upstream cifar.evaluate config.json files; see scripts/aggregate.py docstring",
           "measured": rows,
           "reported_table1": {m: dict(zip(["UA", "RA", "TA", "MIA", "avg_gap", "RTE_s_A100"], v)) for m, v in REPORTED_T1.items()},
           "reported_table2": {m: dict(zip(["RA_aff", "UA_aff", "TA_aff", "avg_gap"], v)) for m, v in REPORTED_T2.items()}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for m in rows:
        r = rows[m]; f = lambda k: f"{r[k]['mean']:.1f}" if r[k]["mean"] is not None else "-"
        print(f"{m:8s} n={r['n_seeds']} UA {f('UA')} RA {f('RA')} TA {f('TA')} MIA {f('MIA')} gap1 {r.get('avg_gap_t1', float('nan')):.1f}"
              f" | RAaff {f('RA_aff')} TAaff {f('TA_aff')} gap2 {r.get('avg_gap_t2', float('nan')):.1f}  (paper gap {REPORTED_T1[m][4]} / {REPORTED_T2[m][3]})")

if __name__ == "__main__": main()
