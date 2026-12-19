# Sourced by the SLURM scripts of the baseline folders (cluster, -c paths). Usage, at the end of such a script:
#   run_and_requeue <script.py> <this script's file name> "$@"
# Runs `uv run <script.py> -c "$@"` in the folder the job was submitted from. Exit 75 = not finished (the job's time
# budget ran out after saving): the same script is queued again (sbatch --export=ALL,RESUBMIT=n), at most
# MAX_RESUBMIT (default 40) times; the next job resumes from the saved state. Any other exit code ends the chain.
run_and_requeue() {
    local py="$1" sh="$2"
    shift 2
    cd "${SLURM_SUBMIT_DIR:-.}" || exit 2
    if [ ! -f "$py" ]; then
        echo "Submit $sh from its own folder (cd <folder> && sbatch $sh): $py not found in $PWD"
        exit 2
    fi
    module purge
    module load Anaconda3
    source activate
    conda activate segmentation
    echo "=== $(date) job ${SLURM_JOB_ID:-?} (chain step ${RESUBMIT:-0}) on $(hostname): uv run $py -c $*"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
    uv run "$py" -c "$@"
    local rc=$?
    echo "=== $(date) exit $rc"
    if [ "$rc" -eq 75 ]; then
        local n=$(( ${RESUBMIT:-0} + 1 ))
        if [ "$n" -le "${MAX_RESUBMIT:-40}" ]; then
            echo "not finished: queueing the next job ($n)"
            sbatch --export=ALL,RESUBMIT=$n "$sh" "$@"
        else
            echo "MAX_RESUBMIT (${MAX_RESUBMIT:-40}) reached: not queueing another job"
        fi
    fi
    exit $rc
}
