# Reproduction: Forgetting Has Neighbors: Localized Collateral Forgetting in Machine Unlearning

**Author:** Mackenzie Arevalo, Mac Labs AI

Paper: [arXiv:2605.31317](https://arxiv.org/abs/2605.31317) (Dolgova, Stich).
Author code: [polina-dolgova/local_teacher_distillation](https://github.com/polina-dolgova/local_teacher_distillation) at `d8a789f3ab042f110ef241818c348d238916d8a2`.

## Links

- Hugging Face Space (private until review): [mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors](https://huggingface.co/spaces/mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors)
- Traces dataset (private): [mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors-traces](https://huggingface.co/datasets/mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors-traces)
- Explainer (private): [mackenzietechdocs/explainer-2605.31317-forgetting-has-neighbors](https://huggingface.co/spaces/mackenzietechdocs/explainer-2605.31317-forgetting-has-neighbors)
- Hub index (private): [Mac-Labs-AI/neurips-2026-reproductions](https://github.com/Mac-Labs-AI/neurips-2026-reproductions)

## Claim and verdict

Hackathon claim (Tables 1 and 2, CIFAR-100, ResNet-56, half of class 25 forgotten): Local Teacher Distillation better matches retraining, globally and in the affected-class neighborhood, than standard unlearning baselines, with residual utility loss and additional training work.

**Verdict: partially reproduced (partially verified).** On the official Modal A10 run (December 5, 2026, five seeds), LTD's own row matches the paper (global Avg. Gap 2.1 pp vs 2.4; affected-class 4.8 vs 4.9) and has the smallest gap among all seven Table 1 methods, including SalUn (next best among the other methods: GA 9.6 globally, FT 11.1 on the affected class). SalUn was evaluated after a same-day finish that completed the seed-0 App. B.2 grid and selected `lr1e-2_m0.9`: 78.3 ± 6.0 / 95.0 ± 0.9 / 67.6 ± 0.7 / 77.8 ± 8.1 (UA / RA / TA / MIA, %), global gap 11.8 (paper 67.2 / 94.3 / 67.9 / 84.0, gap 10.6). Several other baseline cells still differ substantially from the paper (IU UA 93.3 ± 1.6 vs 70.6; AMUN UA 89.7 ± 1.2 vs 67.4), in part because the paper's selection rule picked IU `a1` and FT/RL `lr3e-2` on this run. That is why the verdict stays partial.


Numbers are percent, mean ± population SD over seeds 0-4. Ours in **bold** are the LTD row.

## Reported vs. measured (Table 1, global)

| Method | UA paper | UA ours | RA paper | RA ours | TA paper | TA ours | MIA paper | MIA ours | Avg. Gap paper | Avg. Gap ours | Selected config |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Retrain | 47.4 | 47.2 ± 2.3 | 99.9 | 99.9 ± 0.0 | 72.1 | 72.2 ± 0.2 | 71.3 | 71.0 ± 2.2 | 0.0 | 0.0 | from scratch, 200 epochs |
| RL | 73.2 | 66.2 ± 8.3 | 94.6 | 89.4 ± 0.6 | 67.9 | 66.2 ± 0.7 | 84.9 | 65.9 ± 14.5 | 12.2 | 10.1 | lr3e-2 |
| FT | 79.0 | 61.1 ± 11.9 | 94.1 | 88.9 ± 0.9 | 67.6 | 65.9 ± 0.9 | 28.6 | 45.1 ± 11.8 | 21.2 | 14.2 | lr3e-2 |
| GA | 68.6 | 69.2 ± 3.0 | 98.6 | 98.0 ± 0.2 | 69.6 | 68.5 ± 0.6 | 65.7 | 59.9 ± 2.5 | 7.7 | 9.6 | lr1e-6 (fallback) |
| IU | 70.6 | 93.3 ± 1.6 | 99.6 | 98.4 ± 2.9 | 71.5 | 70.3 ± 2.6 | 69.1 | 32.0 ± 8.1 | 6.6 | 22.1 | a1 |
| SalUn | 67.2 | 78.3 ± 6.0 | 94.3 | 95.0 ± 0.9 | 67.9 | 67.6 ± 0.7 | 84.0 | 77.8 ± 8.1 | 10.6 | 11.8 | lr1e-2_m0.9 |
| AMUN | 67.4 | 89.7 ± 1.2 | 94.3 | 99.4 ± 0.0 | 72.6 | 71.5 ± 0.1 | 45.3 | 30.1 ± 2.6 | 13.0 | 21.1 | advonly_lr1e-2 |
| LTD | 53.4 | **52.6 ± 6.0** | 99.4 | **99.5 ± 0.0** | 70.8 | **70.8 ± 0.4** | 69.4 | **72.3 ± 6.0** | 2.4 | **2.1** | lr1e-4 |

## Reported vs. measured (Table 2, affected class)

| Method | RA_aff paper | RA_aff ours | UA_aff paper | UA_aff ours | TA_aff paper | TA_aff ours | Avg. Gap paper | Avg. Gap ours |
|---|---|---|---|---|---|---|---|---|
| Retrain | 99.7 | 99.8 ± 0.2 | 47.4 | 47.2 ± 2.3 | 49.6 | 49.4 ± 2.2 | 0.0 | 0.0 |
| RL | 88.2 | 83.8 ± 5.7 | 73.2 | 66.2 ± 8.3 | 50.2 | 48.6 ± 6.1 | 12.6 | 11.9 |
| FT | 95.2 | 84.3 ± 7.5 | 79.0 | 61.1 ± 11.9 | 58.6 | 53.2 ± 10.4 | 15.0 | 11.1 |
| GA | 66.6 | 68.6 ± 1.2 | 68.6 | 69.2 ± 3.0 | 31.0 | 29.2 ± 3.1 | 24.3 | 24.5 |
| IU | 74.6 | 93.1 ± 2.9 | 70.6 | 93.3 ± 1.6 | 32.0 | 42.0 ± 3.3 | 21.9 | 20.0 |
| SalUn | 81.2 | 91.8 ± 4.2 | 67.2 | 78.3 ± 6.0 | 43.0 | 50.4 ± 2.1 | 15.0 | 13.4 |
| AMUN | 87.0 | 98.9 ± 0.9 | 67.4 | 89.7 ± 1.2 | 54.4 | 54.2 ± 4.6 | 12.4 | 16.1 |
| LTD | 97.4 | **97.7 ± 1.3** | 53.4 | **52.6 ± 6.0** | 43.0 | **42.4 ± 4.6** | 4.9 | **4.8** |

Runtime, Modal A10: LTD 268.6 ± 1.3 s vs retrain 2148.8 ± 49.6 s (ratio 0.125; paper 0.145 on an A100). See `DEVIATIONS.md` and `results/tables_measured.json`.

## How to rerun

```bash
pip install modal && modal token set ...
cd code
bash run.sh modal         # stage 1 + stage 2 + eval, at most 2 A10s, resumable
python3 scripts/aggregate.py --root <run-root> --out /tmp/t.json   # CPU: rebuild tables
```

The December 5 volume already holds the finished official run. Rerunning would only be needed to finish SalUn; do not relaunch unless a new budget has been approved. See `DEVIATIONS.md`.

## Files

| Path | Contents |
|---|---|
| `code/` | portable Modal script, stage-2 helpers, aggregator, environment lock |
| `results/` | measured tables, selected configs, stage-1 summary. Full logs and training histories are on the traces dataset, not in git |
| `DEVIATIONS.md` | every difference from the paper's protocol |

The hackathon submission form's takeaway is not in this repository; it is for the human author.
