#!/usr/bin/env bash
# End-to-end reproduction of arXiv 2605.31317 (CIFAR-100, ResNet-56, 50% deletion of class 25 'couch').
# Stage 1: full + retrained ResNet-56, 200 epochs, seeds 0-4.
# Stage 2: hyperparameter selection on seed 0 with the paper's retrain-free rule (App. B.2:
#          among configs with affected-class RA > 70% and overall RA > 90%, lowest Df accuracy;
#          else highest overall RA), then the selected config for seeds 0-4.
#          Methods: LTD (ours to test), GA, FT, RL, SalUn, IU (WoodFisher), AMUN (std + advonly).
# Stage 3: evaluation (UA/RA/TA/SVC-MIA, affected-class metrics, similarity bins) and aggregation.
# Usage: bash run.sh [WORKDIR]   (one CUDA GPU >= 8 GB)
#        bash run.sh modal       (the run reported here: same pipeline on Modal A10 GPUs, see modal_app.py;
#                                 needs the modal CLI and MODAL_TOKEN_ID/MODAL_TOKEN_SECRET; results land in ./modal_out)
set -euo pipefail
if [ "${1:-}" = modal ]; then
  HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
  modal run --detach modal_app.py && modal volume get --force ltd-repro-2605-31317 / ./modal_out; exit $?
fi
HERE="$(cd "$(dirname "$0")" && pwd)"; W="${1:-$HERE/work}"; mkdir -p "$W"/{logs,runs,results}; cd "$W"
COMMIT=d8a789f3ab042f110ef241818c348d238916d8a2; CLS=25; FRAC=0.5; SEEDS="0 1 2 3 4"
[ -d upstream ] || git clone -q https://github.com/polina-dolgova/local_teacher_distillation upstream
git -C upstream checkout -q $COMMIT
[ -d .venv ] || uv venv -q --python 3.12 .venv; . .venv/bin/activate
uv pip install -q -r "$HERE/env/requirements.lock.txt" --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128
mkdir -p data; ln -sfn ../data upstream/data; cd upstream; export PYTHONUNBUFFERED=1

# ---- stage 1
for s in $SEEDS; do for kind in full retrain; do
  f=0.0; [ $kind = retrain ] && f=$FRAC; out=../runs/${kind}_s$s
  [ -f $out/summary.json ] && continue
  python -m cifar.retrain.train_resnet56_filtered --save-dir $out --data-root ../data --dataset-name cifar100 \
    --class-to-forget $CLS --class-fraction-to-forget $f --nesterov --device cuda --seed $s > ../logs/${kind}_s$s.log 2>&1 || echo "FAILED ${kind}_s$s"
done; done

# ---- stage 2 + 3: seed-0 grid over the App. B.2 ranges -> B.2 selection rule -> selected config on seeds 0-4,
#      then the authors' cifar.evaluate (test and train splits) against each seed's retrained model. Resumable.
cd "$W"; LTD_ROOT="$W" python "$HERE/scripts/stage2.py"
LTD_ROOT="$W" python "$HERE/scripts/stage2_retrain_eval.py"   # Retrain row through the same evaluate call
python "$HERE/scripts/aggregate.py" --root "$W" --out "$HERE/results/tables_measured.json"
