#!/bin/bash
# The vertebra pipeline on the DGX Spark: stage1.py -s (CT -> shared frozen TotalSegmentator encoder -> components + TS
# decoders -> 4-colour vertebrae), then stage2.py -s (landmark models + experiment 3's level model -> the level of
# every vertebra) on VerSe test and RSNA2022 -> evaluation/pipeline/. tmux session 'run' (the name the training folders
# use too: one GPU job at a time), 64 GB memory cap, retries (both scripts resume), email when done.
#   ./run_pipeline.sh                                           # stage 1, then stage 2
#   STAGES=2 STAGE2_ARGS="--level-run level_x" ./run_pipeline.sh  # stage 2 only, another level model
#   STAGE1_ARGS="--test-set rsna" STAGE2_ARGS="--test-set rsna" ./run_pipeline.sh
#   NOTIFY=0 ./run_pipeline.sh                                  # no email (only the Spark sends one, see the end)
# The same settings can go in config.sh next to this file. run_stage1.sh runs stage 1 alone.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"

[ -f ~/.config/spark-notify/.env ] && source ~/.config/spark-notify/.env
[ -f config.sh ] && source config.sh

if [ -z "${TMUX:-}" ]; then
    if tmux has-session -t run 2>/dev/null; then
        echo "Error: tmux session 'run' already exists (another GPU job?). Aborting."
        exit 1
    fi
    FWD=()
    for v in STAGES STAGE1_ARGS STAGE2_ARGS MAX_ATTEMPTS NOTIFY; do
        if [ -n "${!v:-}" ]; then FWD+=(-e "$v=${!v}"); fi
    done
    if [ -t 1 ]; then
        exec tmux new-session -s run "${FWD[@]}" "bash '$PWD/run_pipeline.sh'"
    fi
    tmux new-session -d -s run "${FWD[@]}" "bash '$PWD/run_pipeline.sh'"
    echo "Started detached in tmux session 'run' (tmux attach -t run)."
    exit 0
fi

STAGES="${STAGES:-1 2}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"     # a crash or the free-RAM guard (exit 75) is run again (= resumed)

# GPU memory is the 128 GB system RAM. CUDA allocations are not counted by this cap (both scripts have their own
# free-RAM guard).
CAP=()
if systemd-run --user --scope -q true 2>/dev/null; then
    CAP=(systemd-run --user --scope -q -p MemoryMax=64G -p MemorySwapMax=0)
fi

LOG="logs/pipeline_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs
echo "pipeline: stages $STAGES (memory cap: ${CAP[*]:-none})" | tee "$LOG"

# run_step <script> <args>: retries; exit code 2 (wrong arguments / no checkpoint / no stage 1 results) is not retried.
run_step() {
    local script=$1 args=$2
    ATTEMPT=1
    while :; do
        echo "=== $script $args: attempt $ATTEMPT/$MAX_ATTEMPTS $(date)" | tee -a "$LOG"
        "${CAP[@]}" uv run python -u "$script" $args 2>&1 | tee -a "$LOG"
        STATUS=${PIPESTATUS[0]}
        [ "$STATUS" -eq 0 ] && return 0
        if [ "$STATUS" -eq 2 ] || [ "$ATTEMPT" -ge "$MAX_ATTEMPTS" ]; then
            return "$STATUS"
        fi
        echo "=== $script exited with $STATUS; running it again (resumes) in 5 min" | tee -a "$LOG"
        free -g | tee -a "$LOG"
        sleep 300
        ATTEMPT=$((ATTEMPT + 1))
    done
}

STATUS=0
FAILED=""
for STAGE in $STAGES; do
    case "$STAGE" in
        1) ARGS="-s ${STAGE1_ARGS:-}"; SCRIPT=stage1.py ;;
        2) ARGS="-s ${STAGE2_ARGS:-}"; SCRIPT=stage2.py ;;
        *) echo "unknown stage $STAGE" | tee -a "$LOG"; STATUS=2; FAILED="$STAGE"; break ;;
    esac
    run_step "$SCRIPT" "$ARGS"
    STATUS=$?
    if [ "$STATUS" -ne 0 ]; then
        FAILED="$SCRIPT"
        break                         # stage 2 needs stage 1's results
    fi
done
echo "=== finished $(date): exit $STATUS ${FAILED:+($FAILED failed)}" | tee -a "$LOG"

# Email: Spark runs only (settings from the Spark's ~/.config/spark-notify/.env; without them no email).
if [ "$STATUS" -eq 0 ]; then
    SUBJECT="DGX Spark: vertebra pipeline completed (stages $STAGES)"
    SUMMARY=$(cat evaluation/pipeline/summary.md evaluation/pipeline/stage1/summary.md 2>/dev/null)
else
    SUBJECT="DGX Spark: vertebra pipeline failed ($FAILED, exit $STATUS)"
    SUMMARY=$(tail -n 25 "$LOG")
fi

if [ "${NOTIFY:-1}" = "0" ]; then
    echo "NOTIFY=0: no email. Subject would be: $SUBJECT" | tee -a "$LOG"
elif [ -z "${SMTP_EMAIL:-}" ] || [ -z "${SMTP_APP_PASSWORD:-}" ] || [ -z "${NOTIFY_EMAIL:-}" ]; then
    echo "No Spark email settings (~/.config/spark-notify/.env): no email. Subject would be: $SUBJECT" | tee -a "$LOG"
else
SUBJECT="$SUBJECT" BODY="Exit code: $STATUS
Stages: $STAGES
Log: $PWD/$LOG

$SUMMARY" uv run python -c \
'import os; from notify import send_email; send_email(os.environ["SUBJECT"], os.environ["BODY"])'
fi

tmux kill-session -t run
