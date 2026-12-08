#!/usr/bin/env bash
# Phase 3: Hindi/Kannada text encoder. Translate train/val captions -> distil MuRIL into the averaged
# model's text space -> evaluate on the Hindi/Kannada test sets with no translation step.
#   bash scripts/run_multilingual.sh        (start with scripts/launch_detached.ps1; safe to re-run)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
TEACHER=outputs/rstp_interp05_seed1/best.pt
CFG=configs/local/rtx4050_rstp_robust_v2.yaml
OUT=outputs/rstp_muril_seed1
mkdir -p outputs/logs
echo "[ml] translating  $(date)"
"$PY" scripts/translate_train_captions.py >> outputs/logs/translate_train.log 2>&1
if [ ! -f "$OUT/.done" ]; then
  echo "[ml] training  $(date)"
  "$PY" train_multilingual.py --teacher "$TEACHER" --config "$CFG" --out "$OUT" --seed 1 >> outputs/logs/rstp_muril_seed1.log 2>&1
fi
if [ ! -f outputs/rstp_interp05_seed1/gallery.npz ]; then
  echo "[ml] gallery for the demo  $(date)"
  "$PY" eval.py --config "$CFG" --checkpoint "$TEACHER" --run rstp_interp05 --results outputs/logs/_gallery_tmp.csv \
      --save-gallery outputs/rstp_interp05_seed1/gallery.npz >> outputs/logs/rstp_muril_seed1.log 2>&1
fi
echo "[ml] evaluating  $(date)"
"$PY" eval.py --config "$CFG" --checkpoint "$TEACHER" --student "$OUT/best.pt" --run rstp_muril \
    --query-sets query_sets/rstpreid/clean.json "query_sets/rstpreid/[hk][in].json" "query_sets/rstpreid/[hk][in]_rom.json" \
    "query_sets/rstpreid/*_s3.json" --results outputs/results_rstpreid_indic.csv >> outputs/logs/rstp_muril_seed1.log 2>&1
echo "[ml] done  $(date)"
