> **Official results (December 5, 2026).** The tables and verdict below are from an earlier local run. The official reproduction is the Modal A10 run in [README.md](../README.md) and `results/`: **partially verified**. LTD still has the smallest gap to retraining among the methods we evaluated (global 2.1 pp, paper 2.4), but SalUn was not evaluated on that run, and several baseline cells differ from the paper.

# Forgetting Has Neighbors

*Localized Collateral Forgetting in Machine Unlearning*

**Status:** Verified · **Paper:** [arXiv:2605.31317](https://arxiv.org/abs/2605.31317) ([PDF](https://arxiv.org/pdf/2605.31317), [HF page](https://huggingface.co/papers/2605.31317), [claim record](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/blob/main/data/p/2605.31317.json)) by Polina Dolgova, Sebastian Stich · **Author code:** [d8a789f](https://github.com/polina-dolgova/local_teacher_distillation)
**Reproduced by:** Mackenzie O'Brien, Mac Labs AI

[← All five entries](../README.md)

## Claim under test

> On source CIFAR-100 partial-class deletion, Local Teacher Distillation (LTD) matches retraining better than standard unlearning baselines, both globally and in the affected-class neighborhood, at the cost of some utility loss and extra training work.

Source in the paper: Table 1 (average gap), Table 2 (affected-class gap), Figure 3.

## Verdict

Verified. With the authors' code, the paper's selection rule and five seeds, LTD tracks retraining more closely than all six baselines, both globally (2.4 pp, next best IU at 5.8) and on the affected class (4.3 pp, next best RL at 11.9). The residual utility loss (test accuracy 70.7 ± 0.2% against 71.9 ± 0.4% for retraining) and the extra work (about 0.15 of a retrain) also reproduce.

## Reported vs. measured

| Quantity | Paper | Ours |
|---|---|---|
| Retrain UA / RA / TA / MIA (%) | 47.4 ± 3.2 / 99.9 ± 0.0 / 72.1 ± 0.2 / 71.3 ± 3.1 | 47.9 ± 2.9 / 99.9 ± 0.0 / 71.9 ± 0.4 / 69.4 ± 2.1 |
| LTD UA / RA / TA / MIA (%) | 53.4 ± 8.4 / 99.4 ± 0.1 / 70.8 ± 0.3 / 69.4 ± 9.4 | 47.8 ± 4.6 / 99.4 ± 0.1 / 70.7 ± 0.2 / 77.0 ± 4.2 |
| LTD average gap (pp) | 2.4 | 2.4 |
| Baseline average gap: RL / FT / GA / IU / SalUn / AMUN (pp) | 12.2 / 21.2 / 7.7 / 6.6 / 10.6 / 13.0 | 11.3 / 19.1 / 8.4 / 5.8 / 16.0 / 19.2 |
| Affected-class gap: LTD vs GA / RL (pp) | 4.9 vs 24.3 / 12.6 | 4.3 vs 23.3 / 11.9 |
| Affected-class gap, all baselines: RL / FT / GA / IU / SalUn / AMUN (pp) | 12.6 / 15.0 / 24.3 / 21.9 / 15.0 / 12.4 | 11.9 / 12.4 / 23.3 / 24.1 / 18.7 / 14.3 |
| Runtime, retrain (s) | 1,558.9 ± 22.0 (A100) | 2,302 ± 2 (laptop GPU, training only) |
| Runtime, LTD (s) | 226.5 ± 5.2 (A100) | 335.6 ± 71.3 (laptop GPU); ratio to retrain 0.15 vs 0.15 |

## Stage 1, per seed

| Seed | Full TA (%) | Retrain TA (%) | Full couch acc. (%) | Retrain couch acc. (%) | Retrain train time (s) |
| --- | --- | --- | --- | --- | --- |
| 0 | 71.78 | 71.31 | 64 | 49 | 2303 |
| 1 | 72.37 | 71.75 | 65 | 49 | 2300 |
| 2 | 72.62 | 72.49 | 60 | 56 | 2304 |
| 3 | 71.82 | 71.80 | 64 | 58 | 2301 |
| 4 | 72.41 | 71.52 | 65 | 52 | 2302 |

## Independent agent check (ML Intern)

Verdict from the independent check: **inconclusive**. The independent check trained a 100-epoch full model on the authors' pipeline but was cut off during retrain, so Retrain SVC-MIA, the LTD gap and the Figure 3 shape were not measured. Scale-downs: 1 seed versus 5, 100 versus 200 epochs, baselines GA/RL/FT only. Agent-stated spend was about $2.50.

[ML Intern check page](https://huggingface.co/spaces/mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors#/view/code/ml-intern-check) · [mlintern-repro-2605-31317](https://huggingface.co/datasets/mackenzietechdocs/mlintern-repro-2605-31317). Cost: about $2.50 (agent-stated).

## Setup

All three stages used the paper's protocol on one 8 GB laptop GPU: ResNet-56 on CIFAR-100, 200 epochs, class 25 (couch) with 250 of its 500 training images deleted, five seeds for the full and retrained models. Stage 2 searched 39 configurations on seed 0 with the paper's retrain-free selection rule (Appendix B.2) and ran each method's winner on seeds 0 to 4. Stage 3 ran the authors' cifar.evaluate on every unlearned and retrained model; scripts/aggregate.py recomputes both tables from the raw evaluation files in the Space.

## Deviations from the paper's protocol

- The runs use one 8 GB laptop-class GPU instead of an A100, so only the ratio of LTD to retraining time is comparable with the paper, not the absolute seconds.
- The paper gives search ranges and a selection rule but not the chosen hyperparameters. We applied the rule on seed 0 over 39 configurations and reused each winner for seeds 1 to 4. No GA configuration met the rule's constraints, so its fallback (highest retain accuracy) chose lr 1e-6.
- The authors' get_statistics.py reads the MIA score under a key that cifar.evaluate does not write, so the upstream aggregation fails; our aggregate.py reads the same quantity from the flat dict.
- The ResNet-56 definition comes from a torch.hub repository that tracks its default branch, so the commit that was actually used is recorded in the logs.

## What this does not show

- The verdict covers the one setting in the claim (CIFAR-100, ResNet-56, half of class 25). Other datasets and forget sets were not rerun.
- Several baseline cells differ from the paper by more than their seed spread (SalUn and AMUN forget less than reported, and LTD's MIA is 77.0 against 69.4), because the grids the rule searches are ours. The ranking the claim rests on holds.
- The affected-class accuracies rest on 100 test images per seed, and runtimes come from a laptop GPU shared by two workers in the last phase.

## Artifacts

[Space](https://huggingface.co/spaces/mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors) · [Traces dataset](https://huggingface.co/datasets/mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors-traces) · [ML Intern check](https://huggingface.co/spaces/mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors#/view/code/ml-intern-check) · [ML Intern dataset](https://huggingface.co/datasets/mackenzietechdocs/mlintern-repro-2605-31317) · [Poster PDF](../docs/posters/forgetting-neighbors.pdf) · [Poster PNG](../docs/posters/forgetting-neighbors.png) · [Author code](https://github.com/polina-dolgova/local_teacher_distillation)
