# Sourced by the SLURM scripts of the baseline folders (cluster, -c paths).
#
# Cluster layout used here:
#   code  /home/s222440401/project/segmentation/baseline/models
#   data  /vast/s222440401/{Verse_validation,agg_data,totalsegmentator_weights}
#   out   /vast/s222440401/segmentation/baseline
#
# Usage at the end of a job script:
#   begin_job
#   run_and_requeue <script.py> <this script's file name> "$@"
# Runs `uv run <script.py> -c "$@"` in the folder the job was submitted from. Exit 75 = not finished (the job's time
# budget ran out after saving): the same script is queued again (sbatch --export=ALL,RESUBMIT=n), at most
# MAX_RESUBMIT (default 40) times; the next job resumes from the saved state. Any other exit code ends the chain.
#
# Extra helpers used by the model scripts so one job can run every file of that step:
#   ensure_nnunet_plans <plans> <this.sh> "$@"   prepare_nnunet.py for one plans set, if the ready marker is missing
#   ensure_prepared <marker> <prepare.py> <this.sh> "$@"
#   ensure_payer_env
#   run_step <script.py> <this.sh> "$@"          run one Python step; exit 75 requeues this.sh
#   compare_results                              evaluation/evaluate.py -c --compare
#   remaining_hours                              hours left of this job's budget (SLURM --time minus 1 h)
#
# Combined run.sh files (one per baseline) call prepare, training.py and test.py in that order.

BASELINE_MODELS=/home/s222440401/project/segmentation/baseline/models
CLUSTER_DATA=/vast/s222440401
CLUSTER_OUT=$CLUSTER_DATA/segmentation/baseline
CLUSTER_LOGS=$CLUSTER_OUT/logs
JOB_BUDGET_H=23
JOB_START=${JOB_START:-$(date +%s)}

begin_job() {
    cd "${SLURM_SUBMIT_DIR:-.}" || exit 2
    # Caches and temp files go to /vast: this cluster's home quota is tight.
    export UV_CACHE_DIR=$CLUSTER_DATA/.cache/uv
    export XDG_CACHE_HOME=$CLUSTER_DATA/.cache
    export TMPDIR=$CLUSTER_DATA/tmp_${USER:-s222440401}
    export TORCH_HOME=$CLUSTER_DATA/.cache/torch
    export MPLCONFIGDIR=$CLUSTER_DATA/.cache/matplotlib
    mkdir -p "$CLUSTER_OUT" "$CLUSTER_LOGS" "$UV_CACHE_DIR" "$TMPDIR" "$TORCH_HOME" "$MPLCONFIGDIR" \
        "$CLUSTER_OUT/evaluation/results"
    module purge
    module load Anaconda3
    source activate
    conda activate segmentation
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    JOB_START=$(date +%s)
    if [ -n "${SLURM_JOB_END_TIME:-}" ]; then
        JOB_BUDGET_H=$(python -c "import time; print(max(0.5, round((${SLURM_JOB_END_TIME} - time.time()) / 3600.0 - 1.0, 3)))")
    elif [ -n "${SLURM_TIMELIMIT:-}" ] && [ "$SLURM_TIMELIMIT" != "UNLIMITED" ]; then
        JOB_BUDGET_H=$(python -c "print(max(0.5, round(${SLURM_TIMELIMIT} / 60.0 - 1.0, 3)))")
    fi
    restrict_allocated_gpus
    BASELINE_JOB_READY=1
    echo "=== $(date) job ${SLURM_JOB_ID:-?} (chain step ${RESUBMIT:-0}) on $(hostname) in $PWD"
    echo "cluster data $CLUSTER_DATA  out $CLUSTER_OUT  code $BASELINE_MODELS  budget ${JOB_BUDGET_H} h"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}  allocated GPUs=${SLURM_GPUS_ON_NODE-?}  SLURM_JOB_GPUS=${SLURM_JOB_GPUS-unset}"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
}

allocated_gpu_count() {
    if [ -n "${SLURM_GPUS_ON_NODE:-}" ]; then
        echo "$SLURM_GPUS_ON_NODE"
        return
    fi
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        scontrol show job "$SLURM_JOB_ID" | sed -n 's/.*AllocTRES=.*gres\/gpu=\([0-9][0-9]*\).*/\1/p' | head -1
    fi
}

# Expand SLURM GPU lists such as 1,5 or 0-1 (IDX ranges) into 1,5 / 0,1.
expand_gpu_idx() {
    python -c '
import sys
out = []
for part in sys.argv[1].replace("gpu:", "").split(","):
    part = part.strip()
    if not part:
        continue
    if "-" in part:
        a, b = part.split("-", 1)
        out.extend(str(i) for i in range(int(a), int(b) + 1))
    else:
        out.append(str(int(part)))
print(",".join(out))
' "$1"
}

allocated_gpu_ids() {
    local raw=""
    if [ -n "${SLURM_JOB_GPUS:-}" ]; then
        raw=$SLURM_JOB_GPUS
    elif [ -n "${GPU_DEVICE_ORDINAL:-}" ]; then
        raw=$GPU_DEVICE_ORDINAL
    elif [ -n "${SLURM_STEP_GPUS:-}" ]; then
        raw=$SLURM_STEP_GPUS
    elif [ -n "${SLURM_JOB_ID:-}" ]; then
        raw=$(scontrol show job -d "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/.*IDX:\([0-9,-]*\).*/\1/p' | head -1)
    fi
    [ -n "$raw" ] || return 0
    expand_gpu_idx "$raw"
}

cvd_count() {
    local cvd="${CUDA_VISIBLE_DEVICES:-}"
    if [ -z "$cvd" ] || [ "$cvd" = "NoDevFiles" ]; then
        echo 0
        return
    fi
    python -c 'import sys; print(len([x for x in sys.argv[1].split(",") if x != ""]))' "$cvd"
}

restrict_allocated_gpus() {
    # This cluster has ConstrainDevices=no, so a job can see every GPU on the node. Pin the job to the GPUs
    # SLURM actually allocated. Picking 0..n-1 is wrong whenever those are not the allocated IDs: two DDP
    # ranks can land on a busy GPU and the first NCCL collective hangs.
    local want visible ids cvd_n
    want=$(allocated_gpu_count)
    [ -n "$want" ] || return 0
    visible=$(nvidia-smi -L 2>/dev/null | wc -l)
    cvd_n=$(cvd_count)
    ids=$(allocated_gpu_ids)
    # SLURM already limited the job to its GPUs (the list may already be remapped to 0..n-1).
    if [ "${cvd_n:-0}" -eq "$want" ] && [ "${visible:-0}" -eq "$want" ]; then
        return 0
    fi
    if [ -n "$ids" ]; then
        export CUDA_VISIBLE_DEVICES=$ids
        echo "node showed ${visible} GPU(s), job allocated $want ($ids): set CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
        return 0
    fi
    if [ "${visible:-0}" -gt "$want" ]; then
        echo "node showed $visible GPU(s), job allocated $want, but SLURM GPU IDs are unknown"
        exit 2
    fi
}

ensure_job() {
    if [ -z "${BASELINE_JOB_READY:-}" ]; then
        begin_job
    fi
}

remaining_hours() {
    local now elapsed
    now=$(date +%s)
    elapsed=$((now - JOB_START))
    python -c "print(max(0.1, round($JOB_BUDGET_H - $elapsed / 3600.0, 3)))"
}

requeue_self() {
    local sh="$1"
    shift
    local n=$(( ${RESUBMIT:-0} + 1 ))
    if [ "$n" -le "${MAX_RESUBMIT:-40}" ]; then
        echo "not finished: queueing the next job ($n)"
        sbatch --export=ALL,RESUBMIT=$n "$sh" "$@"
    else
        echo "MAX_RESUBMIT (${MAX_RESUBMIT:-40}) reached: not queueing another job"
    fi
}

run_py() {
    echo "=== $(date) uv run $*"
    uv run "$@"
}

run_py_hours() {
    local py="$1"
    shift
    local hours
    hours=$(remaining_hours)
    echo "=== $(date) uv run $py -c --hours $hours $*"
    uv run "$py" -c --hours "$hours" "$@"
}

run_step() {
    local py="$1" sh="$2"
    shift 2
    ensure_job
    cd "${SLURM_SUBMIT_DIR:-.}" || exit 2
    if [ ! -f "$py" ]; then
        echo "Submit $sh from its own folder (cd <folder> && sbatch $sh): $py not found in $PWD"
        exit 2
    fi
    run_py_hours "$py" "$@"
    local rc=$?
    echo "=== $(date) $py exit $rc"
    if [ "$rc" -eq 75 ]; then
        requeue_self "$sh" "$@"
        exit 75
    fi
    if [ "$rc" -ne 0 ]; then
        exit $rc
    fi
}

run_and_requeue() {
    local py="$1" sh="$2"
    shift 2
    run_step "$py" "$sh" "$@"
    exit 0
}

run_test_and_compare() {
    local py="$1" sh="$2"
    shift 2
    ensure_job
    cd "${SLURM_SUBMIT_DIR:-.}" || exit 2
    if [ ! -f "$py" ]; then
        echo "Submit $sh from its own folder (cd <folder> && sbatch $sh): $py not found in $PWD"
        exit 2
    fi
    run_py_hours "$py" "$@"
    local rc=$?
    echo "=== $(date) $py exit $rc"
    if [ "$rc" -eq 75 ]; then
        requeue_self "$sh" "$@"
        exit 75
    fi
    if [ "$rc" -ne 0 ]; then
        exit $rc
    fi
    compare_results
    exit $?
}

nnunet_ready_marker() {
    echo "$CLUSTER_OUT/nnUNet/nnUNet_preprocessed/Dataset701_VerSeOfficial/${1}.3d_fullres.ready"
}

ensure_nnunet_plans() {
    local plans="$1" sh="$2"
    shift 2
    ensure_job
    local marker hours rc
    marker=$(nnunet_ready_marker "$plans")
    if [ -f "$marker" ]; then
        echo "$plans already ready: $marker"
        return 0
    fi
    mkdir -p "$CLUSTER_OUT/nnUNet"
    echo "waiting for nnU-Net prepare lock $CLUSTER_OUT/nnUNet/prepare.lock"
    exec 9>"$CLUSTER_OUT/nnUNet/prepare.lock"
    flock 9
    if [ -f "$marker" ]; then
        echo "$plans already ready: $marker"
        exec 9>&-
        return 0
    fi
    hours=$(remaining_hours)
    echo "$plans not ready ($marker missing): running $BASELINE_MODELS/prepare_nnunet.py --plans $plans"
    (cd "$BASELINE_MODELS" && uv run prepare_nnunet.py -c --plans "$plans" --hours "$hours")
    rc=$?
    echo "=== $(date) prepare_nnunet.py exit $rc"
    exec 9>&-
    if [ "$rc" -eq 75 ]; then
        requeue_self "$sh" "$@"
        exit 75
    fi
    if [ "$rc" -ne 0 ]; then
        exit $rc
    fi
}

ensure_prepared() {
    local marker="$1" py="$2" sh="$3"
    shift 3
    ensure_job
    local hours rc
    if [ -f "$marker" ]; then
        echo "prepared data already there: $marker"
        return 0
    fi
    hours=$(remaining_hours)
    echo "prepared data missing ($marker): running $py"
    uv run "$py" -c --hours "$hours"
    rc=$?
    echo "=== $(date) $py exit $rc"
    if [ "$rc" -eq 75 ]; then
        requeue_self "$sh" "$@"
        exit 75
    fi
    if [ "$rc" -ne 0 ]; then
        exit $rc
    fi
}

ensure_payer_env() {
    ensure_job
    cd "${SLURM_SUBMIT_DIR:-.}" || exit 2
    export UV_PROJECT_ENVIRONMENT=$CLUSTER_OUT/payer_venv
    if [ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]; then
        echo "Payer environment: $UV_PROJECT_ENVIRONMENT"
        return 0
    fi
    echo "Payer environment missing: running uv sync into $UV_PROJECT_ENVIRONMENT"
    uv sync
    local rc=$?
    if [ "$rc" -ne 0 ] || [ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]; then
        echo "uv sync failed. On a login node: cd $BASELINE_MODELS/payer && UV_CACHE_DIR=$CLUSTER_DATA/.cache/uv UV_PROJECT_ENVIRONMENT=$CLUSTER_OUT/payer_venv uv sync"
        exit 2
    fi
}

compare_results() {
    echo "=== $(date) evaluation/evaluate.py -c --compare"
    (cd "$BASELINE_MODELS" && unset UV_PROJECT_ENVIRONMENT && uv run evaluation/evaluate.py -c --compare)
}
