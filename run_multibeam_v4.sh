#!/usr/bin/env bash
# Run one architecture on the four non-beam-filtered-noise variants.
# A failed/incomplete stage deliberately blocks rerunning until inspected.
set -Eeuo pipefail
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
repo_dir="$PWD"
export CMB_ML_DATA="${CMB_ML_DATA:-/bigdata/cmb_project/data}"
export MPLBACKEND=Agg
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
dataset_name=I_512_2250_planck_best_fit_wide_Basic_CRN_v4
dataset="$CMB_ML_DATA/Datasets/$dataset_name"
beams=(NoneBeam Common20p6 Planck CMBML)

mode="${1:-}"
case "$mode" in
    smoke) campaign=multibeam_v4_smoke ;;
    production) campaign=multibeam_v4 ;;
    *) echo "Usage: bash $0 {smoke|production}" >&2; exit 2 ;;
esac
for beam in "${beams[@]}"; do
    test -d "$dataset/Simulation_$beam/Train" || { echo "Missing input: $dataset/Simulation_$beam/Train" >&2; exit 1; }
done
test -d "$dataset/Simulation_Working/Simulation_CMB_Power_Spectra" || { echo "Missing theory directory" >&2; exit 1; }

state_root="$dataset/Runs/$campaign/State/cmbNNCS"
log_root="$dataset/Runs/$campaign/Logs"
mkdir -p "$state_root" "$log_root"
exec 9>"$state_root/queue.lock"
flock -n 9 || { echo "cmbNNCS queue already running" >&2; exit 1; }
if [[ "$mode" == production ]]; then
    smoke_complete="$dataset/Runs/multibeam_v4_smoke/State/cmbNNCS/complete"
    if [[ ! -f "$smoke_complete" ]] || [[ "$(cat "$smoke_complete")" != "$(git rev-parse HEAD)" ]]; then
        echo "Complete all four smoke runs on this exact commit before launching production." >&2
        exit 1
    fi
fi
exec > >(tee -a "$log_root/cmbNNCS.log") 2>&1
echo "=== $(date -Is) cmbNNCS $mode CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES ==="
git rev-parse HEAD
git status --short
if [[ -n "$(git status --porcelain)" ]]; then
    echo "Commit the model repository changes before starting the queue." >&2
    exit 1
fi
expected_cmbml=00070cfc37e7647f7deec515f1e5867289ac4dda
conda run --no-capture-output -n cmb-ml-cmbnncs python -c 'import cmbml, sys; info=cmbml.BUILD_INFO; print(info); assert info["head"] == sys.argv[1] and not info["dirty"], "Unexpected CMB-ML build"' "$expected_cmbml"
# Record which checkout generated the stage markers.
# If a stage fails, inspect the logs and its outputs, then choose a deliberate
# restart or a fresh campaign; do not restart a training stage over its outputs.
run_stage() {
    local tag="$1"; shift
    local done_file="$state_root/$tag.done"
    local started_file="$state_root/$tag.started"
    if [[ -f "$done_file" ]]; then
        echo "Already completed: $tag"
        return
    fi
    if [[ -e "$started_file" ]]; then
        echo "Incomplete stage: $tag. Inspect its outputs/logs before restarting." >&2
        exit 1
    fi
    printf '%s\n' "$(date -Is)" > "$started_file"
    echo "=== $(date -Is): $tag ==="
    printf ' %q' "$@"; printf '\n'
    "$@"
    mv "$started_file" "$done_file"
}

# CMB-ML is the committed sibling checkout on Markov (matching the installation).
cmbml_repo="${CMBML_REPO:-$repo_dir/../cmb-ml}"
test -f "$cmbml_repo/main_map_common_prep.py"
test "$(git -C "$cmbml_repo" rev-parse HEAD)" = "$expected_cmbml"
test -z "$(git -C "$cmbml_repo" status --porcelain)"
conda run --no-capture-output -n cmb-ml python -c 'import cmbml, sys; info=cmbml.BUILD_INFO; print(info); assert info["head"] == sys.argv[1] and not info["dirty"], "Unexpected CMB-ML build"' "$expected_cmbml"
args=(campaign="$campaign")
prep_args=(+n_infer_cap=null)
if [[ "$mode" == smoke ]]; then
    # 12 training maps exercise the actual production batch size of 12.
    args+=(splits.Train.n_sims=12 n_infer_cap=1 splits.Valid.n_sims_cap=12 num_epochs=1)
    prep_args+=(splits.Train.n_sims=12 +n_infer_cap=1 splits.Valid.n_sims_cap=12)
fi
run_cmbnncs() {
    conda run --no-capture-output -n cmb-ml-cmbnncs python -u main_cmbnncs_multibeam_v4.py "${args[@]}" "$@"
}
common_prep() {
    local beam="$1"; shift
    local run_root="Runs/$campaign/$beam/cmbNNCS"
    (cd "$cmbml_repo" &&
        conda run --no-capture-output -n cmb-ml python -u main_map_common_prep.py \
        --config-name=config_sim_multibeam dataset_name="$dataset_name" analysis_beam="$beam" \
        pipeline.data_preprocess.ordering=PLANAR \
        pipeline.get_data_stats.dir_name="$run_root/Simulation_Statistics" \
        pipeline.data_preprocess.dir_name="$run_root/Simulation_Preprocessed_PLANAR_float32" \
        "${prep_args[@]}" "$@")
}
run_stage shared_init run_cmbnncs analysis_beam=NoneBeam 'stages=[init]'
init_path="$dataset/Runs/$campaign/Initializations/cmbNNCS/F_Model_Init/base_unet8_1.pth"
sha256sum "$init_path"

check_bundles() {
    conda run --no-capture-output -n cmb-ml-cmbnncs python - "$dataset/Runs/$campaign/$1/cmbNNCS/Model" "$mode" <<'PY_CHECK'
from pathlib import Path
import sys
import numpy as np

root, mode = Path(sys.argv[1]), sys.argv[2]
counts = dict(Train=1000, Valid=250, TestVT=200, TestFP=200, TestFW=200,
              TestFLeft=100, TestFRight=100, TestFLow=100, TestFHigh=100)
if mode == "smoke":
    counts = {split: 1 for split in counts}
    counts.update(Train=12, Valid=12)
for split, n in counts.items():
    true = np.load(root / "Raw_Bundle" / f"true_{split}.npy", allow_pickle=False)
    if true.shape != (n, 1279) or not np.isfinite(true).all():
        raise ValueError(f"Invalid truth bundle: {split} {true.shape}")
    if split != "Train":
        pred = np.load(root / "Analysis_Bundle" / f"pred_{split}_best.npy", allow_pickle=False)
        if pred.shape != true.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid prediction bundle: {split} {pred.shape}")
        print(f"{split}: {pred.shape}, finite")
PY_CHECK
}

for beam in "${beams[@]}"; do
    run_stage "${beam}_stats" common_prep "$beam" compute_statistics=true preprocess_maps=false
    run_stage "${beam}_preprocess" common_prep "$beam" compute_statistics=false preprocess_maps=true
    run_stage "${beam}_check" run_cmbnncs analysis_beam="$beam" 'stages=[check]'
    run_stage "${beam}_train" run_cmbnncs analysis_beam="$beam" 'stages=[train]'
    if [[ "$mode" == production ]]; then
        run_stage "${beam}_loss_plot" run_cmbnncs analysis_beam="$beam" 'stages=[loss_plot]'
    fi
    run_stage "${beam}_predict" run_cmbnncs analysis_beam="$beam" 'stages=[predict]'
    run_stage "${beam}_postprocess" run_cmbnncs analysis_beam="$beam" 'stages=[postprocess]'
    run_stage "${beam}_common_post" run_cmbnncs analysis_beam="$beam" 'stages=[common_post]'
    run_stage "${beam}_power_spectrum" run_cmbnncs analysis_beam="$beam" 'stages=[power_spectrum]'
    run_stage "${beam}_bundle" run_cmbnncs analysis_beam="$beam" 'stages=[bundle]'
    run_stage "${beam}_verify" check_bundles "$beam"
done
git rev-parse HEAD > "$state_root/complete"
echo "=== $(date -Is) cmbNNCS $mode complete ==="
