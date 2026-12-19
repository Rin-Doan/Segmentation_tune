#!/bin/bash
# Train + evaluate training.py on the DGX Spark, then evaluate the final checkpoint on VerSe (evaluation.py), as
# classification/*/run_training.sh: tmux session 'run', 64 GB memory cap, retries, wandb (inside training.py), email
# when both are done. Spark only: always runs -s.
#   ./run_training.sh                                       # = training.py -s, then evaluation.py -s (run 'binary')
#   RUN_NAME=binary_b ./run_training.sh                     # = training.py -s --run-name binary_b
#   RUN_NAME=binary_nosize EXTRA_ARGS="--size-weight 0" ./run_training.sh   # + extra training.py options
#   NOTIFY=0 ./run_training.sh                              # no email (only the Spark sends one, see the end)
#   WANDB_MODE=offline ./run_training.sh                    # wandb without network (sync later)
# The same settings can go in config.sh next to this file.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# Load environment (SMTP settings for the email: only on the Spark) and config
[ -f ~/.config/spark-notify/.env ] && source ~/.config/spark-notify/.env
[ -f config.sh ] && source config.sh

# Start or attach to tmux (one GPU job at a time on the GB10: the session name 'run' is shared with the other
# training folders on purpose). Without a terminal (launched by a script) start it detached. The settings are handed
# to the tmux session explicitly (a running tmux server would not pass this shell's environment on).
if [ -z "${TMUX:-}" ]; then
    if tmux has-session -t run 2>/dev/null; then
        echo "Error: tmux session 'run' already exists (another GPU job?). Aborting."
        exit 1
    fi
    FWD=()
    for v in RUN_NAME EXTRA_ARGS MAX_ATTEMPTS NOTIFY WANDB_MODE; do
        if [ -n "${!v:-}" ]; then FWD+=(-e "$v=${!v}"); fi
    done
    if [ -t 1 ]; then
        exec tmux new-session -s run "${FWD[@]}" "bash '$PWD/run_training.sh'"
    fi
    tmux new-session -d -s run "${FWD[@]}" "bash '$PWD/run_training.sh'"
    echo "Started detached in tmux session 'run' (tmux attach -t run)."
    exit 0
fi

# What to run: always -s (Spark paths); RUN_NAME = run folder and wandb name. training.py resumes from
# <out>/<run>/checkpoint_latest.pth by itself, and only evaluates once training is finished.
TRAIN_ARGS="-s"
[ -n "${RUN_NAME:-}" ] && TRAIN_ARGS="$TRAIN_ARGS --run-name $RUN_NAME"
[ -n "${EXTRA_ARGS:-}" ] && TRAIN_ARGS="$TRAIN_ARGS $EXTRA_ARGS"   # e.g. --size-weight 0, --size-band fixed
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"     # a crash or the free-RAM guard (exit 75) is run again (= resumed)

# The GB10's GPU memory is the 128 GB system RAM: cap the job so a runaway cannot take the machine down. Falls back
# to no cap when there is no user systemd.
CAP=()
if systemd-run --user --scope -q true 2>/dev/null; then
    CAP=(systemd-run --user --scope -q -p MemoryMax=64G -p MemorySwapMax=0)
fi

LOG="logs/training_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs
echo "training.py $TRAIN_ARGS, then evaluation.py (memory cap: ${CAP[*]:-none})" | tee "$LOG"

# run_step <script> <args>: runs it with retries (a crash or the free-RAM guard (exit 75) is run again; both scripts
# resume by themselves); exit code 2 (wrong arguments / paths) is not retried. Sets STATUS and ATTEMPT.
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

# 1) training (+ RSNA val evaluation), 2) VerSe evaluation of the final checkpoint (evaluation.py, resumable: scans
# already in verse*/per_study.csv are skipped). VerSe only runs when training succeeded.
EVAL_ARGS="-s"
[ -n "${RUN_NAME:-}" ] && EVAL_ARGS="$EVAL_ARGS --run-name $RUN_NAME"
run_step training.py "$TRAIN_ARGS"
TRAIN_STATUS=$STATUS
TRAIN_ATTEMPTS=$ATTEMPT
EVAL_STATUS=skipped
if [ "$TRAIN_STATUS" -eq 0 ]; then
    run_step evaluation.py "$EVAL_ARGS"
    EVAL_STATUS=$STATUS
    # evaluation.py exits 1 when some scans failed (rest scored, listed in failures.csv): still a result
fi
echo "=== finished $(date): training exit $TRAIN_STATUS, VerSe evaluation exit $EVAL_STATUS" | tee -a "$LOG"

# Email result: Spark training only. This script always runs -s, and the email settings come from the Spark's
# ~/.config/spark-notify/.env; without them (another machine) no email is sent. The cluster (-c) never sends one.
if [ "$TRAIN_STATUS" -eq 0 ] && [ "$EVAL_STATUS" = "0" ]; then
    SUBJECT="DGX Spark: Training + VerSe evaluation completed (segmentation experiment1 binary)"
elif [ "$TRAIN_STATUS" -eq 0 ]; then
    SUBJECT="DGX Spark: Training completed, VerSe evaluation exit $EVAL_STATUS (segmentation experiment1 binary)"
else
    SUBJECT="DGX Spark: Training failed (segmentation experiment1 binary, exit $TRAIN_STATUS)"
fi
if [ "$TRAIN_STATUS" -eq 0 ]; then
    SUMMARY="$(sed -n '/^# Experiment 1/,/^## Ordered Dice per cut/p' "$LOG" | head -n 45)

$(sed -n '/^# VerSe validation/,$p' "$LOG" | head -n 60)"
else
    SUMMARY=$(tail -n 25 "$LOG")
fi

if [ "${NOTIFY:-1}" = "0" ]; then
    echo "NOTIFY=0: no email. Subject would be: $SUBJECT" | tee -a "$LOG"
elif [ -z "${SMTP_EMAIL:-}" ] || [ -z "${SMTP_APP_PASSWORD:-}" ] || [ -z "${NOTIFY_EMAIL:-}" ]; then
    echo "No Spark email settings (~/.config/spark-notify/.env): no email. Subject would be: $SUBJECT" | tee -a "$LOG"
else
SUBJECT="$SUBJECT" BODY="Exit codes: training $TRAIN_STATUS (attempts: $TRAIN_ATTEMPTS), VerSe evaluation $EVAL_STATUS
Args: $TRAIN_ARGS / $EVAL_ARGS
Log: $PWD/$LOG

$SUMMARY" uv run python -c \
'import os; from notify import send_email; send_email(os.environ["SUBJECT"], os.environ["BODY"])'
fi

tmux kill-session -t run
