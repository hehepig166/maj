#!/usr/bin/env bash
# Run from the maj checkout with the research Python environment active.
set -e
run_dir=${1:?supply a workspace output directory}
parent=${2:?supply the frozen imitation checkpoint}
runtime=${PYTHON:-python}
playing=${PLAYING_DIR:-$run_dir/playing}
config=()
if [[ -n "${3:-}" ]]; then config=(--config "$3"); fi
"$runtime" -m scripts.scale_discard_rollouts "$run_dir/data" "$parent" "${config[@]}" --workers "${ROLLOUT_WORKERS:-8}"
"$runtime" -m scripts.fit_discard_scaling "$run_dir/data" "$run_dir/fits" "$parent" "${config[@]}" --workers "${FIT_WORKERS:-2}" --device "${FIT_DEVICE:-cpu}"
for stage in screen confirm; do
    "$runtime" -m scripts.evaluate_discard_scaling "$stage" "$playing" "$run_dir/fits" "$parent" "${config[@]}" --workers "${EVAL_WORKERS:-8}"
done
"$runtime" -m scripts.report_discard_scaling "$run_dir/data" "$run_dir/fits" "$playing" "$run_dir/report.json"
