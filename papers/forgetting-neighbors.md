# Forgetting Has Neighbors

*Localized Collateral Forgetting in Machine Unlearning*

**Status:** In progress · **Paper:** [arXiv:2605.31317](https://arxiv.org/abs/2605.31317) ([HF page](https://huggingface.co/papers/2605.31317)) by Polina Dolgova, Sebastian Stich · **Author code:** [d8a789f](https://github.com/polina-dolgova/local_teacher_distillation)
**Reproduced by:** Mackenzie O'Brien, Mac Labs AI

[← All five entries](../README.md)

## Claim under test

> On source CIFAR-100 partial-class deletion, Local Teacher Distillation (LTD) matches retraining better than standard unlearning baselines, both globally and in the affected-class neighborhood, at the cost of some utility loss and extra training work.

Source in the paper: Table 1 (average gap), Table 2 (affected-class gap), Figure 3.

## Verdict

Pending. The runs are in progress, and this entry's verdict is set from its results files when they finish, not before.

## Reported vs. measured

| Quantity | Paper | Ours |
|---|---|---|
| Retrain UA / RA / TA / MIA (%) | 47.4±3.2 / 99.9±0.0 / 72.1±0.2 / 71.3±3.1 | pending |
| LTD UA / RA / TA / MIA (%) | 53.4±8.4 / 99.4±0.1 / 70.8±0.3 / 69.4±9.4 | pending |
| LTD average gap (pp) | 2.4 | pending |
| Baseline average gap: RL / FT / GA / IU / SalUn / AMUN (pp) | 12.2 / 21.2 / 7.7 / 6.6 / 10.6 / 13.0 | pending |
| Affected-class gap: LTD vs GA / RL (pp) | 4.9 vs 24.3 / 12.6 | pending |
| Runtime, LTD vs retrain (s, A100) | 226.5±5.2 vs 1558.9±22.0 | pending |

## Setup

The plan is the paper's own protocol: ResNet-56 on CIFAR-100, 200 epochs, five seeds for both the full and the retrained models, class 25 (couch), 50% of that class deleted. The author code is cloned at a pinned commit by the run script and is not vendored here.

## Deviations from the paper's protocol

- The runs use one 8 GB laptop-class GPU instead of an A100, so only the ratio of LTD to retraining time is comparable with the paper, not the absolute seconds.
- The paper gives search ranges and a retrain-free selection rule (Appendix B.2) but not the chosen hyperparameters. We apply the rule on seed 0 and reuse that configuration for seeds 1 to 4.
- The ResNet-56 definition comes from a torch.hub repository that tracks its default branch, so the commit that was actually used is recorded in the logs.

## What this does not show

- No measured number exists yet, so nothing here supports or contradicts the paper's claim.

## Artifacts

[Space](https://huggingface.co/spaces/mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors) · [Traces dataset](https://huggingface.co/datasets/mackenzietechdocs/repro-2605.31317-forgetting-has-neighbors-traces) · [Author code](https://github.com/polina-dolgova/local_teacher_distillation)
