#!/usr/bin/env bash
# Run one architecture on the six distinct beam/noise variants.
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
variants=(NoneBeam Common20p6 Planck CMBML Common20p6_BeamedNoise CMBML_BeamedNoise)

mode="${1:-}"
case "$mode" in
    smoke) campaign=multibeam_v4_smoke ;;
    production) campaign=multibeam_v4 ;;
    *) echo "Usage: bash $0 {smoke|production}" >&2; exit 2 ;;
esac
test -d "$dataset/Simulation_Working/Simulation_CMB_Power_Spectra" || { echo "Missing theory directory" >&2; exit 1; }

state_root="$dataset/Runs/$campaign/State/cmbNNCS"
log_root="$dataset/Runs/$campaign/Logs"
mkdir -p "$state_root" "$log_root"
exec 9>"$state_root/queue.lock"
flock -n 9 || { echo "cmbNNCS queue already running" >&2; exit 1; }
if [[ "$mode" == production ]]; then
    smoke_complete="$dataset/Runs/multibeam_v4_smoke/State/cmbNNCS/complete"
    if [[ ! -f "$smoke_complete" ]] || [[ "$(cat "$smoke_complete")" != "$(git rev-parse HEAD)" ]]; then
        echo "Complete all six smoke runs on this exact commit before launching production." >&2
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
    prep_args=(splits.Train.n_sims=12 +n_infer_cap=1 splits.Valid.n_sims_cap=12)
fi
run_cmbnncs() {
    local variant="$1"; shift
    local beam="${variant%_BeamedNoise}"
    local run_root="Runs/$campaign/$variant/cmbNNCS/"
    conda run --no-capture-output -n cmb-ml-cmbnncs python -u main_cmbnncs_multibeam_v4.py "${args[@]}" \
        analysis_beam="$beam" run_root="$run_root" \
        pipeline.make_sims.dir_name="Simulation_$variant" \
        "hydra.run.dir=Logs/$campaign/cmbNNCS/$variant/$(date +%Y-%m-%d-%H-%M-%S-%N)" "$@"
}
common_prep() {
    local variant="$1"; shift
    local beam="${variant%_BeamedNoise}"
    local sim_config=config_sim_multibeam
    if [[ "$variant" == *_BeamedNoise ]]; then
        sim_config=config_sim_multibeam_beamed
    fi
    local run_root="Runs/$campaign/$variant/cmbNNCS"
    (cd "$cmbml_repo" &&
        conda run --no-capture-output -n cmb-ml python -u main_map_common_prep.py \
        --config-name="$sim_config" dataset_name="$dataset_name" analysis_beam="$beam" \
        pipeline.make_sims.dir_name="Simulation_$variant" \
        "hydra.run.dir=Logs/$campaign/cmbNNCS/$variant/$(date +%Y-%m-%d-%H-%M-%S-%N)" \
        pipeline.data_preprocess.ordering=PLANAR \
        pipeline.get_data_stats.dir_name="$run_root/Simulation_Statistics" \
        pipeline.data_preprocess.dir_name="$run_root/Simulation_Preprocessed_PLANAR_float32" \
        "${prep_args[@]}" "$@")
}
run_stage shared_init run_cmbnncs NoneBeam 'stages=[init]'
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

check_beamed_inputs() {
    python3 - "$dataset" "$1" "$mode" 12 <<'PY_INPUT'
from pathlib import Path
import sys

dataset, variant, mode, smoke_valid = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
counts = dict(Train=1000, Valid=250, TestVT=200, TestFP=200, TestFW=200,
              TestFLeft=100, TestFRight=100, TestFLow=100, TestFHigh=100)
if mode == "smoke":
    counts = {split: 1 for split in counts}
    counts.update(Train=12, Valid=smoke_valid)
dest = dataset / f"Simulation_{variant}"
ref = dataset / f"Simulation_{variant.removesuffix('_BeamedNoise')}"
names = ["cmb_map_fid.fits"] + [f"obs_{f}_map.fits" for f in (100, 143, 217, 353)]
for split, n in counts.items():
    for i in range(n):
        for name in names:
            rel = Path(split) / f"sim{i:04d}" / name
            try:
                ready = (dest / rel).stat().st_size == (ref / rel).stat().st_size > 0
            except FileNotFoundError:
                ready = False
            if not ready:
                print(f"Missing or incomplete input: {dest / rel}", file=sys.stderr)
                sys.exit(3)
print(f"All expected inputs present at the expected sizes: {dest.name}")
PY_INPUT
}

wait_for_inputs() {
    local variant="$1"
    if [[ "$variant" != *_BeamedNoise ]]; then
        test -d "$dataset/Simulation_$variant/Train" || {
            echo "Missing input: $dataset/Simulation_$variant/Train" >&2; exit 1;
        }
        return
    fi
    # Do not wait for either beamed variant before running the original four.
    # If transfer is still running after those, wait up to six hours by default.
    local deadline=$((SECONDS + ${TRANSFER_WAIT_SECONDS:-21600}))
    local rc
    while true; do
        if check_beamed_inputs "$variant"; then
            return
        else
            rc=$?
        fi
        if [[ "$rc" != 3 || "$mode" == smoke || "$SECONDS" -ge "$deadline" ]]; then
            echo "Input readiness check failed for $variant; restart the queue after checking the transfer." >&2
            exit 1
        fi
        echo "$(date -Is): Waiting for $variant transfer (retry in 60 seconds)."
        sleep 60
    done
}

for variant in "${variants[@]}"; do
    if [[ -f "$state_root/${variant}_verify.done" ]]; then
        echo "Already verified: $variant"
        continue
    fi
    wait_for_inputs "$variant"
    run_stage "${variant}_stats" common_prep "$variant" compute_statistics=true preprocess_maps=false
    run_stage "${variant}_preprocess" common_prep "$variant" compute_statistics=false preprocess_maps=true
    run_stage "${variant}_check" run_cmbnncs "$variant" 'stages=[check]'
    run_stage "${variant}_train" run_cmbnncs "$variant" 'stages=[train]'
    if [[ "$mode" == production ]]; then
        run_stage "${variant}_loss_plot" run_cmbnncs "$variant" 'stages=[loss_plot]'
    fi
    run_stage "${variant}_predict" run_cmbnncs "$variant" 'stages=[predict]'
    run_stage "${variant}_postprocess" run_cmbnncs "$variant" 'stages=[postprocess]'
    run_stage "${variant}_common_post" run_cmbnncs "$variant" 'stages=[common_post]'
    run_stage "${variant}_power_spectrum" run_cmbnncs "$variant" 'stages=[power_spectrum]'
    run_stage "${variant}_bundle" run_cmbnncs "$variant" 'stages=[bundle]'
    run_stage "${variant}_verify" check_bundles "$variant"
done
git rev-parse HEAD > "$state_root/complete"
echo "=== $(date -Is) cmbNNCS $mode complete ==="
