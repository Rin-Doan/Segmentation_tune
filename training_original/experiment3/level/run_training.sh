#!/bin/bash
# Train training.py (experiment3 level model) on the DGX Spark, then test the best checkpoint (chosen on VerSe val
# during training) with test.py: level model on the ground-truth vertebrae (--mode gt; the stage-1 vertebrae are
# scored by ../../inference/stage2.py) and zero-shot TotalSegmentator on VerSe test and RSNA2022 ->
# evaluation/<run>/best/ (as experiment2/four_colour/run_training.sh): tmux session 'run', 64 GB memory cap, retries,
# wandb (inside training.py), email when done. Spark only: always runs -s. Needs landmarks.py (run_landmarks.sh) to
# have finished. ../../run_all.sh trains all three models of the pipeline and runs inference/ after them.
#   ./run_training.sh                                   # = training.py -s, then test.py -s --mode gt
#   TEST=0 ./run_training.sh                            # training only
#   RUN_NAME=level_b ./run_training.sh                  # = --run-name level_b
#   RUN_NAME=x EXTRA_ARGS="--epochs 50" ./run_training.sh   # + extra training.py options
#   NOTIFY=0 ./run_training.sh                          # no email (only the Spark sends one, see the end)
#   WANDB_MODE=offline ./run_training.sh                # wandb without network (sync later)
# The same settings can go in config.sh next to this file.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"

[ -f ~/.config/spark-notify/.env ] && source ~/.config/spark-notify/.env
[ -f config.sh ] && source config.sh

# One GPU job at a time on the GB10: the tmux session name 'run' is shared with the other training folders on purpose.
if [ -z "${TMUX:-}" ]; then
    if tmux has-session -t run 2>/dev/null; then
        echo "Error: tmux session 'run' already exists (another GPU job?). Aborting."
        exit 1
    fi
    FWD=()
    for v in RUN_NAME EXTRA_ARGS MAX_ATTEMPTS NOTIFY WANDB_MODE TEST; do
        if [ -n "${!v:-}" ]; then FWD+=(-e "$v=${!v}"); fi
    done
    if [ -t 1 ]; then
        exec tmux new-session -s run "${FWD[@]}" "bash '$PWD/run_training.sh'"
    fi
    tmux new-session -d -s run "${FWD[@]}" "bash '$PWD/run_training.sh'"
    echo "Started detached in tmux session 'run' (tmux attach -t run)."
    exit 0
fi

TRAIN_ARGS="-s"
[ -n "${RUN_NAME:-}" ] && TRAIN_ARGS="$TRAIN_ARGS --run-name $RUN_NAME"
TEST_ARGS="$TRAIN_ARGS --mode gt"
RUN="${RUN_NAME:-level_no_sacrum_official}"   # training.py's default run name
[ -n "${EXTRA_ARGS:-}" ] && TRAIN_ARGS="$TRAIN_ARGS $EXTRA_ARGS"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"     # a crash or the free-RAM guard (exit 75) is run again (= resumed)

# GPU memory is the 128 GB system RAM. Note: CUDA allocations are not counted by this cap (both scripts have their
# own free-RAM guard).
CAP=()
if systemd-run --user --scope -q true 2>/dev/null; then
    CAP=(systemd-run --user --scope -q -p MemoryMax=64G -p MemorySwapMax=0)
fi

LOG="logs/training_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs
echo "training.py $TRAIN_ARGS, then test.py (best checkpoint; TEST=${TEST:-1}) (memory cap: ${CAP[*]:-none})" | tee "$LOG"

# run_step <script> <args>: retries (both scripts resume by themselves); exit code 2 (wrong arguments) is not retried.
run_step() {
    local script=$1 args=$2
    ATTEMPT=1
    while :; do
        echo "=== $script $args: attempt $ATTEMPT/$MAX_ATTEMPTS $(date)" | tee -a "$LOG"
        "${CAP[@]}" uv run python -u "$script" $args 2>&1 | tee -a "$LOG"
        STATUS=${PIPESTATUS[0]}
        [ "$STATUS" -eq 0 ] && break
        if [ "$STATUS" -eq 2 ] || [ "$ATTEMPT" -ge "$MAX_ATTEMPTS" ]; then
            break
        fi
        echo "=== $script exited with $STATUS; running it again (resumes) in 5 min" | tee -a "$LOG"
        free -g | tee -a "$LOG"
        sleep 300
        ATTEMPT=$((ATTEMPT + 1))
    done
}

run_step training.py "$TRAIN_ARGS"
TRAIN_STATUS=$STATUS
TRAIN_ATTEMPTS=$ATTEMPT
TEST_STATUS=skipped
if [ "$TRAIN_STATUS" -eq 0 ] && [ "${TEST:-1}" != "0" ]; then
    run_step test.py "$TEST_ARGS"
    TEST_STATUS=$STATUS
fi
echo "=== finished $(date): training exit $TRAIN_STATUS, test exit $TEST_STATUS" | tee -a "$LOG"

# Email: Spark training only (settings from the Spark's ~/.config/spark-notify/.env; without them no email).
if [ "$TRAIN_STATUS" -eq 0 ] && [ "$TEST_STATUS" = "0" ]; then
    SUBJECT="DGX Spark: Training + test completed (segmentation experiment3 level)"
elif [ "$TRAIN_STATUS" -eq 0 ]; then
    SUBJECT="DGX Spark: Training completed, test exit $TEST_STATUS (segmentation experiment3 level)"
else
    SUBJECT="DGX Spark: Training failed (segmentation experiment3 level, exit $TRAIN_STATUS)"
fi
if [ "$TEST_STATUS" = "0" ]; then
    SUMMARY=$(cat "evaluation/$RUN/best/verse_test/comparison.md" "evaluation/$RUN/best/rsna/comparison.md" 2>/dev/null)
elif [ "$TRAIN_STATUS" -eq 0 ]; then
    SUMMARY=$(grep -E '^(epoch|best model)' "$LOG" | tail -n 12)
else
    SUMMARY=$(tail -n 25 "$LOG")
fi

if [ "${NOTIFY:-1}" = "0" ]; then
    echo "NOTIFY=0: no email. Subject would be: $SUBJECT" | tee -a "$LOG"
elif [ -z "${SMTP_EMAIL:-}" ] || [ -z "${SMTP_APP_PASSWORD:-}" ] || [ -z "${NOTIFY_EMAIL:-}" ]; then
    echo "No Spark email settings (~/.config/spark-notify/.env): no email. Subject would be: $SUBJECT" | tee -a "$LOG"
else
SUBJECT="$SUBJECT" BODY="Exit codes: training $TRAIN_STATUS (attempts: $TRAIN_ATTEMPTS), test $TEST_STATUS
Args: $TRAIN_ARGS
Log: $PWD/$LOG

$SUMMARY" uv run python -c \
'import os; from notify import send_email; send_email(os.environ["SUBJECT"], os.environ["BODY"])'
fi

tmux kill-session -t run
