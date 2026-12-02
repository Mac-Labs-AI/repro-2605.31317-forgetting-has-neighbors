# Forgetting Has Neighbors

*Localized Collateral Forgetting in Machine Unlearning*

**Status:** In progress · **Paper:** [arXiv:2605.31317](https://arxiv.org/abs/2605.31317) ([PDF](https://arxiv.org/pdf/2605.31317), [HF page](https://huggingface.co/papers/2605.31317), [claim record](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/blob/main/data/p/2605.31317.json)) by Polina Dolgova, Sebastian Stich · **Author code:** [d8a789f](https://github.com/polina-dolgova/local_teacher_distillation)
**Reproduced by:** Mackenzie O'Brien, Mac Labs AI

[← All five entries](../README.md)

## Claim under test

> On source CIFAR-100 partial-class deletion, Local Teacher Distillation (LTD) matches retraining better than standard unlearning baselines, both globally and in the affected-class neighborhood, at the cost of some utility loss and extra training work.

Source in the paper: Table 1 (average gap), Table 2 (affected-class gap), Figure 3.

## Verdict

Pending. The claim compares LTD with six baselines against retraining, and none of the unlearning methods has run. What we can say is that the target is reproduced: our retrained models reach 71.8 ± 0.4% test accuracy against the paper's 72.1 ± 0.2%, and deleting half of the couch class costs the model about 11 points of couch test accuracy.

## Reported vs. measured

| Quantity | Paper | Ours |
|---|---|---|
| Retrain TA (%), test split, epoch 200, 5 seeds | 72.1 ± 0.2 | 71.8 ± 0.4 |
| Full-model TA (%), same protocol | not a paper headline | 72.2 ± 0.4 |
| Couch (class 25) test accuracy, full → retrain (%) | not tabulated | 63.6 ± 2.1 → 52.8 ± 4.1 |
| Retrain UA / RA / MIA (%) | 47.4 ± 3.2 / 99.9 ± 0.0 / 71.3 ± 3.1 | pending (stage 3) |
| LTD UA / RA / TA / MIA (%) | 53.4 ± 8.4 / 99.4 ± 0.1 / 70.8 ± 0.3 / 69.4 ± 9.4 | pending |
| LTD average gap (pp) | 2.4 | pending |
| Baseline average gap: RL / FT / GA / IU / SalUn / AMUN (pp) | 12.2 / 21.2 / 7.7 / 6.6 / 10.6 / 13.0 | pending |
| Affected-class gap: LTD vs GA / RL (pp) | 4.9 vs 24.3 / 12.6 | pending |
| Runtime, retrain (s) | 1,558.9 ± 22.0 (A100) | 2,302 ± 2 (laptop GPU, training only) |
| Runtime, LTD (s) | 226.5 ± 5.2 (A100) | pending; only the ratio is comparable |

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

Stage 1 used the paper's own protocol: ResNet-56 on CIFAR-100, 200 epochs, five seeds for both the full and the retrained models, class 25 (couch), 50% of that class deleted (250 of 500 training images). The author code is cloned at a pinned commit by the run script and is not vendored here. Stage 2 will select hyperparameters on seed 0 with the paper's retrain-free rule, then run LTD, GA, FT, RL, SalUn, IU and AMUN on seeds 0 to 4. Stage 3 is the evaluation.

## Deviations from the paper's protocol

- The runs use one 8 GB laptop-class GPU instead of an A100, so only the ratio of LTD to retraining time is comparable with the paper, not the absolute seconds.
- The paper gives search ranges and a retrain-free selection rule (Appendix B.2) but not the chosen hyperparameters. We will apply the rule on seed 0 and reuse that configuration for seeds 1 to 4.
- The ResNet-56 definition comes from a torch.hub repository that tracks its default branch, so the commit that was actually used is recorded in the logs.

## What this does not show

- Stage 1 says nothing about LTD. Matching the retrained model's test accuracy is a precondition for a fair comparison, not evidence for the claim.
- The paper's retrain UA, RA and MIA still need the authors' evaluation script, which runs in stage 3.
- The couch accuracies rest on 100 test images per seed, so a one-image change moves them by a point, and the seed-to-seed spread for the retrained models (49% to 58%) is wider than for the full models (60% to 65%).

## Artifacts

[Space](https://huggingface.co/spaces/mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors) · [Traces dataset](https://huggingface.co/datasets/mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors-traces) · [ML Intern check](https://huggingface.co/spaces/mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors#/view/code/ml-intern-check) · [ML Intern dataset](https://huggingface.co/datasets/mackenzietechdocs/mlintern-repro-2605-31317) · [Poster PDF](../docs/posters/forgetting-neighbors.pdf) · [Poster PNG](../docs/posters/forgetting-neighbors.png) · [Author code](https://github.com/polina-dolgova/local_teacher_distillation)
