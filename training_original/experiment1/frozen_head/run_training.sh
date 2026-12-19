#!/bin/bash
# Train + evaluate frozen_head.py on the DGX Spark, as classification/*/run_training.sh: tmux session 'run', 64 GB memory
# cap, retries, wandb (inside frozen_head.py), email when done.
# Spark only: always runs frozen_head.py -s.
#   ./run_training.sh                                       # = uv run frozen_head.py -s (run 'frozen_head')
#   RUN_NAME=frozen_head_b ./run_training.sh                # = frozen_head.py -s --run-name frozen_head_b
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
    for v in RUN_NAME MAX_ATTEMPTS NOTIFY WANDB_MODE; do
        if [ -n "${!v:-}" ]; then FWD+=(-e "$v=${!v}"); fi
    done
    if [ -t 1 ]; then
        exec tmux new-session -s run "${FWD[@]}" "bash '$PWD/run_training.sh'"
    fi
    tmux new-session -d -s run "${FWD[@]}" "bash '$PWD/run_training.sh'"
    echo "Started detached in tmux session 'run' (tmux attach -t run)."
    exit 0
fi

# What to run: always -s (Spark paths); RUN_NAME = run folder and wandb name. frozen_head.py resumes from
# <out>/<run>/checkpoint_latest.pth by itself, and only evaluates once training is finished.
TRAIN_ARGS="-s"
[ -n "${RUN_NAME:-}" ] && TRAIN_ARGS="$TRAIN_ARGS --run-name $RUN_NAME"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"     # a crash or the free-RAM guard (exit 75) is run again (= resumed)

# The GB10's GPU memory is the 128 GB system RAM: cap the job so a runaway cannot take the machine down. Falls back
# to no cap when there is no user systemd.
CAP=()
if systemd-run --user --scope -q true 2>/dev/null; then
    CAP=(systemd-run --user --scope -q -p MemoryMax=64G -p MemorySwapMax=0)
fi

LOG="logs/training_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs
echo "frozen_head.py $TRAIN_ARGS (memory cap: ${CAP[*]:-none})" | tee "$LOG"

ATTEMPT=1
while :; do
    echo "=== attempt $ATTEMPT/$MAX_ATTEMPTS $(date)" | tee -a "$LOG"
    "${CAP[@]}" uv run python -u frozen_head.py $TRAIN_ARGS 2>&1 | tee -a "$LOG"
    STATUS=${PIPESTATUS[0]}
    [ "$STATUS" -eq 0 ] && break
    # 2 = wrong arguments or paths not found: running again cannot help
    if [ "$STATUS" -eq 2 ] || [ "$ATTEMPT" -ge "$MAX_ATTEMPTS" ]; then
        break
    fi
    echo "=== frozen_head.py exited with $STATUS; running it again (resumes from its last checkpoint) in 5 min" | tee -a "$LOG"
    free -g | tee -a "$LOG"
    sleep 300
    ATTEMPT=$((ATTEMPT + 1))
done

# Email result: Spark training only. This script always runs -s, and the email settings come from the Spark's
# ~/.config/spark-notify/.env; without them (another machine) no email is sent. The cluster (-c) never sends one.
if [ "$STATUS" -eq 0 ]; then
    SUBJECT="DGX Spark: Training completed (segmentation experiment1 frozen_head)"
    SUMMARY=$(sed -n '/^# Experiment 1/,$p' "$LOG" | head -n 60)
else
    SUBJECT="DGX Spark: Training failed (segmentation experiment1 frozen_head, exit $STATUS)"
    SUMMARY=$(tail -n 25 "$LOG")
fi

if [ "${NOTIFY:-1}" = "0" ]; then
    echo "NOTIFY=0: no email. Subject would be: $SUBJECT" | tee -a "$LOG"
elif [ -z "${SMTP_EMAIL:-}" ] || [ -z "${SMTP_APP_PASSWORD:-}" ] || [ -z "${NOTIFY_EMAIL:-}" ]; then
    echo "No Spark email settings (~/.config/spark-notify/.env): no email. Subject would be: $SUBJECT" | tee -a "$LOG"
else
SUBJECT="$SUBJECT" BODY="Exit code: $STATUS (attempts: $ATTEMPT)
Args: $TRAIN_ARGS
Log: $PWD/$LOG

$SUMMARY" uv run python -c \
'import os; from notify import send_email; send_email(os.environ["SUBJECT"], os.environ["BODY"])'
fi

tmux kill-session -t run
