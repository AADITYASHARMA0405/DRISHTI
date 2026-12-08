#!/usr/bin/env bash
# Phase 3: average baseline and robust-v2 weights (scripts/interpolate_weights.py) and evaluate.
#   bash scripts/run_interp.sh            # alpha sweep on seed 1, then alpha=0.5 on seeds 1-3
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
CFG=configs/local/rtx4050_rstp_robust_v2.yaml
mk() {  # seed alpha run
  [ -f "outputs/$3/best.pt" ] || "$PY" scripts/interpolate_weights.py --a "outputs/rstp_baseline_seed$1/best.pt" \
      --b "outputs/rstp_robust_v2_seed$1/best.pt" --alpha "$2" --out "outputs/$3/best.pt"
}
for A in 0.3 0.5 0.7; do
  RUN=rstp_interp${A/./}_sweep_seed1; mk 1 "$A" "$RUN"
  "$PY" eval.py --config "$CFG" --checkpoint "outputs/$RUN/best.pt" --run "rstp_interp${A/./}_sweep" \
      --query-sets query_sets/rstpreid/clean.json "query_sets/rstpreid/*_s3.json" --results outputs/results_interp_sweep.csv
  rm "outputs/$RUN/best.pt"
done
for S in 1 2 3; do
  RUN=rstp_interp05_seed$S; mk "$S" 0.5 "$RUN"
  "$PY" eval.py --config "$CFG" --checkpoint "outputs/$RUN/best.pt" --run rstp_interp05 \
      --query-sets "query_sets/rstpreid/*_s*.json" --results outputs/results_rstpreid.csv
  "$PY" eval.py --config "$CFG" --checkpoint "outputs/$RUN/best.pt" --run rstp_interp05 \
      --query-sets query_sets/rstpreid/clean.json "query_sets/rstpreid/[hk][in]*.json" --results outputs/results_rstpreid_indic.csv
done
"$PY" scripts/summarise_results.py --results outputs/results_rstpreid.csv --out outputs/summary_rstpreid.md > /dev/null
"$PY" scripts/summarise_results.py --results outputs/results_rstpreid_indic.csv --out outputs/summary_rstpreid_indic.md > /dev/null
echo "[interp] done"
