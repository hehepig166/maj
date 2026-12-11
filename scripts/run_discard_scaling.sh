#!/usr/bin/env bash
# Run from the maj checkout with the research Python environment active.
set -eu
run_dir=${1:?supply a workspace output directory}
parent=${2:?supply the frozen imitation checkpoint}
runtime=${PYTHON:-python}
"$runtime" -m scripts.scale_discard_rollouts "$run_dir/data" "$parent" --workers "${ROLLOUT_WORKERS:-8}"
"$runtime" -m scripts.fit_discard_scaling "$run_dir/data" "$run_dir/fits" "$parent" --workers "${FIT_WORKERS:-2}" --device "${FIT_DEVICE:-cpu}"
for stage in screen confirm; do
    "$runtime" -m scripts.evaluate_discard_scaling "$stage" "$run_dir/playing" "$run_dir/fits" "$parent" --workers "${EVAL_WORKERS:-8}"
done
"$runtime" -m scripts.report_discard_scaling "$run_dir/data" "$run_dir/fits" "$run_dir/playing" "$run_dir/report.json"
